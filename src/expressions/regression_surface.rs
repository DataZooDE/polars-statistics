//! Regression inference / diagnostics expressions added with the
//! anofox-regression 0.12 surface (phase 22): Breusch-Pagan and White
//! heteroskedasticity tests, exact (Konis) separation detection, the
//! nested-model F test and the per-term ANOVA table.
//!
//! Every expression works on the complete cases of its columns: rows with a
//! null or non-finite value in any input column are dropped before fitting.
//! Degenerate input (no complete rows, a failed fit) gives NaN fields rather
//! than an error, so one bad group does not abort a `group_by`.

use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::diagnostics::{
    breusch_pagan, condition_diagnostic, detect_separation, variance_decomposition_proportions,
    white_test, HeteroskedasticityTest,
};
use anofox_regression::inference::{
    anova_table, nested_f_test, nested_f_test_indices, AnovaTableOptions, AnovaType, NestedFTest,
    NestedFTestOptions,
};
use anofox_regression::solvers::{FittedRegressor, OlsRegressor, Regressor};

/// Complete-case design: `y` from `inputs[0]`, x columns from
/// `inputs[x_start..]`, keeping rows where every column is non-null and
/// finite.
fn complete_cases(inputs: &[Series], x_start: usize) -> PolarsResult<(Mat<f64>, Col<f64>)> {
    let y = super::inputs::as_f64(&inputs[0])?;
    let xs: Vec<Float64Chunked> = inputs[x_start..]
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<Vec<_>>>()?;
    let n = y.len();
    let rows: Vec<usize> = (0..n)
        .filter(|&i| {
            y.get(i).is_some_and(f64::is_finite)
                && xs.iter().all(|c| c.get(i).is_some_and(f64::is_finite))
        })
        .collect();
    let x = Mat::from_fn(rows.len(), xs.len(), |r, j| {
        xs[j].get(rows[r]).unwrap_or(f64::NAN)
    });
    let y = Col::from_fn(rows.len(), |r| y.get(rows[r]).unwrap_or(f64::NAN));
    Ok((x, y))
}

// ============================================================================
// Breusch-Pagan / White
// ============================================================================

/// Kwargs of `pl_breusch_pagan`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct BreuschPaganKwargs {
    /// Fit the linear model (and the auxiliary regression) with an intercept.
    pub with_intercept: bool,
    /// Koenker's studentized statistic (`lmtest::bptest` default) when
    /// `true`, the original Breusch-Pagan (1979) statistic when `false`.
    pub studentize: bool,
}

impl Default for BreuschPaganKwargs {
    fn default() -> Self {
        Self {
            with_intercept: true,
            studentize: true,
        }
    }
}

/// Kwargs of `pl_white_test`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct WhiteTestKwargs {
    /// Fit the linear model with an intercept.
    pub with_intercept: bool,
}

impl Default for WhiteTestKwargs {
    fn default() -> Self {
        Self {
            with_intercept: true,
        }
    }
}

/// Output dtype of the heteroskedasticity tests: `{statistic, df, p_value}`.
#[cfg(feature = "python")]
fn heteroskedasticity_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "heteroskedasticity".into(),
        DataType::Struct(vec![
            Field::new("statistic".into(), DataType::Float64),
            Field::new("df".into(), DataType::Float64),
            Field::new("p_value".into(), DataType::Float64),
        ]),
    ))
}

fn heteroskedasticity_output(t: Option<HeteroskedasticityTest>) -> PolarsResult<Series> {
    let (stat, df, p) = t.map_or((f64::NAN, f64::NAN, f64::NAN), |t| {
        (t.statistic, t.df, t.p_value)
    });
    StructChunked::from_series(
        "heteroskedasticity".into(),
        1,
        [
            &Series::new("statistic".into(), [stat]),
            &Series::new("df".into(), [df]),
            &Series::new("p_value".into(), [p]),
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// OLS residuals of `y ~ x` (complete cases), `None` when the fit fails.
fn ols_residuals(x: &Mat<f64>, y: &Col<f64>, with_intercept: bool) -> Option<Col<f64>> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return None;
    }
    OlsRegressor::builder()
        .with_intercept(with_intercept)
        .compute_inference(false)
        .build()
        .fit(x, y)
        .ok()
        .map(|f| f.result().residuals.clone())
}

/// Public Rust-callable variant of `ps.breusch_pagan`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = x columns (the model's
/// regressors, also used as the auxiliary regressors, as `bptest(lm(y ~ x))`).
pub fn breusch_pagan_fit(inputs: &[Series], kwargs: &BreuschPaganKwargs) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return Err(
            polars_err!(ComputeError: "breusch_pagan: expected y and at least one x column"),
        );
    }
    let (x, y) = complete_cases(inputs, 1)?;
    let test = ols_residuals(&x, &y, kwargs.with_intercept)
        .and_then(|e| breusch_pagan(&e, &x, kwargs.studentize).ok());
    heteroskedasticity_output(test)
}

/// Public Rust-callable variant of `ps.white_test`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = x columns. The auxiliary
/// regressors are x, its squares and pairwise cross-products
/// (`bptest(fit, ~ x1 * x2 + I(x1^2) + I(x2^2))`).
pub fn white_test_fit(inputs: &[Series], kwargs: &WhiteTestKwargs) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return Err(polars_err!(ComputeError: "white_test: expected y and at least one x column"));
    }
    let (x, y) = complete_cases(inputs, 1)?;
    let test = ols_residuals(&x, &y, kwargs.with_intercept).and_then(|e| white_test(&e, &x).ok());
    heteroskedasticity_output(test)
}

/// Kwargs of `pl_breusch_pagan_z` (Breusch-Pagan with custom auxiliary
/// regressors).
#[derive(Deserialize, Clone, Debug)]
pub struct BreuschPaganZKwargs {
    /// Number of auxiliary-regressor columns `z` (the last `n_z` inputs).
    pub n_z: usize,
    /// Fit the linear model (and the auxiliary regression) with an intercept.
    #[serde(default = "default_true")]
    pub with_intercept: bool,
    /// Koenker's studentized statistic (default) or the original one.
    #[serde(default = "default_true")]
    pub studentize: bool,
}

/// Public Rust-callable variant of `ps.breusch_pagan(..., z=...)`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..len - n_z]` = model x columns,
/// the last `n_z` inputs = auxiliary regressors z (R
/// `lmtest::bptest(lm(y ~ x), varformula = ~ z)`). Complete cases over every
/// column.
pub fn breusch_pagan_z_fit(
    inputs: &[Series],
    kwargs: &BreuschPaganZKwargs,
) -> PolarsResult<Series> {
    let k = kwargs.n_z;
    if k == 0 || inputs.len() < 2 + k {
        return Err(polars_err!(
            ComputeError: "breusch_pagan: expected y, at least one x column and {} z column(s)",
            k
        ));
    }
    let (all, y) = complete_cases(inputs, 1)?;
    let p = all.ncols() - k;
    let x = Mat::from_fn(all.nrows(), p, |i, j| all[(i, j)]);
    let z = Mat::from_fn(all.nrows(), k, |i, j| all[(i, p + j)]);
    let test = ols_residuals(&x, &y, kwargs.with_intercept)
        .and_then(|e| breusch_pagan(&e, &z, kwargs.studentize).ok());
    heteroskedasticity_output(test)
}

/// Breusch-Pagan test with custom auxiliary regressors.
/// inputs[0] = y, then x columns, then the last `n_z` z columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=heteroskedasticity_output_dtype)]
fn pl_breusch_pagan_z(inputs: &[Series], kwargs: BreuschPaganZKwargs) -> PolarsResult<Series> {
    breusch_pagan_z_fit(inputs, &kwargs)
}

/// Breusch-Pagan heteroskedasticity test expression.
/// inputs[0] = y, inputs[1..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=heteroskedasticity_output_dtype)]
fn pl_breusch_pagan(inputs: &[Series], kwargs: BreuschPaganKwargs) -> PolarsResult<Series> {
    breusch_pagan_fit(inputs, &kwargs)
}

/// White heteroskedasticity test expression.
/// inputs[0] = y, inputs[1..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=heteroskedasticity_output_dtype)]
fn pl_white_test(inputs: &[Series], kwargs: WhiteTestKwargs) -> PolarsResult<Series> {
    white_test_fit(inputs, &kwargs)
}

// ============================================================================
// Exact separation detection
// ============================================================================

/// Kwargs of `pl_detect_separation`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct DetectSeparationKwargs {
    /// Include an intercept column in the linear program.
    pub with_intercept: bool,
}

impl Default for DetectSeparationKwargs {
    fn default() -> Self {
        Self {
            with_intercept: true,
        }
    }
}

/// Output dtype of `pl_detect_separation`:
/// `{separated: bool, infinite: list[f64], direction: list[f64]}`.
#[cfg(feature = "python")]
fn detect_separation_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "separation".into(),
        DataType::Struct(vec![
            Field::new("separated".into(), DataType::Boolean),
            Field::new(
                "infinite".into(),
                DataType::List(Box::new(DataType::Float64)),
            ),
            Field::new(
                "direction".into(),
                DataType::List(Box::new(DataType::Float64)),
            ),
        ]),
    ))
}

fn detect_separation_output(
    separated: Option<bool>,
    infinite: Vec<f64>,
    direction: Vec<f64>,
) -> PolarsResult<Series> {
    let sep = Series::new("separated".into(), [separated]);
    let inf = Series::new("infinite".into(), [Series::new("item".into(), infinite)]);
    let dir = Series::new("direction".into(), [Series::new("item".into(), direction)]);
    StructChunked::from_series("separation".into(), 1, [&sep, &inf, &dir].into_iter())
        .map(|ca| ca.into_series())
}

/// Public Rust-callable variant of `ps.detect_separation`.
///
/// Input contract: `inputs[0]` = binary y (0/1), `inputs[1..]` = x columns.
/// Output: `separated` (null when there are no complete rows), and per
/// coefficient (intercept first when fitted) `infinite` (`±inf` for the
/// coefficients that diverge along the separating direction, 0 otherwise)
/// and the separating `direction`.
pub fn detect_separation_fit(
    inputs: &[Series],
    kwargs: &DetectSeparationKwargs,
) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return Err(
            polars_err!(ComputeError: "detect_separation: expected y and at least one x column"),
        );
    }
    let (x, y) = complete_cases(inputs, 1)?;
    if x.nrows() == 0 {
        return detect_separation_output(None, vec![], vec![]);
    }
    let r = detect_separation(&x, &y, kwargs.with_intercept);
    detect_separation_output(Some(r.separated), r.infinite, r.direction)
}

/// Exact (linear-programming) separation check for a binary response.
/// inputs[0] = y (0/1), inputs[1..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=detect_separation_output_dtype)]
fn pl_detect_separation(inputs: &[Series], kwargs: DetectSeparationKwargs) -> PolarsResult<Series> {
    detect_separation_fit(inputs, &kwargs)
}

// ============================================================================
// Nested-model F test
// ============================================================================

/// Kwargs of `pl_nested_f_test`.
#[derive(Deserialize, Clone, Debug)]
pub struct NestedFTestKwargs {
    /// Number of reduced-model columns (they follow `y` in the inputs; the
    /// full-model columns come after them).
    pub n_reduced: usize,
    /// Fit both models with an intercept.
    #[serde(default = "default_true")]
    pub with_intercept: bool,
}

fn default_true() -> bool {
    true
}

/// Output dtype of `pl_nested_f_test`.
#[cfg(feature = "python")]
fn nested_f_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "nested_f_test".into(),
        DataType::Struct(vec![
            Field::new("f_statistic".into(), DataType::Float64),
            Field::new("df1".into(), DataType::UInt32),
            Field::new("df2".into(), DataType::UInt32),
            Field::new("p_value".into(), DataType::Float64),
            Field::new("rss_reduced".into(), DataType::Float64),
            Field::new("rss_full".into(), DataType::Float64),
            Field::new("adj_r_squared_reduced".into(), DataType::Float64),
            Field::new("adj_r_squared_full".into(), DataType::Float64),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.nested_f_test`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..1 + n_reduced]` = reduced-model
/// columns, the remaining inputs = full-model columns (the reduced design must
/// lie in the span of the full one; an empty reduced model is the
/// intercept-only model). Equivalent to R `anova(lm(reduced), lm(full))`.
/// Non-nested models give NaN / null fields.
pub fn nested_f_test_fit(inputs: &[Series], kwargs: &NestedFTestKwargs) -> PolarsResult<Series> {
    let k = kwargs.n_reduced;
    if inputs.len() < 2 + k {
        return Err(polars_err!(
            ComputeError: "nested_f_test: expected y, {} reduced column(s) and at least one full-model column",
            k
        ));
    }
    let (x, y) = complete_cases(inputs, 1)?;
    let x_reduced = Mat::from_fn(x.nrows(), k, |i, j| x[(i, j)]);
    let x_full = Mat::from_fn(x.nrows(), x.ncols() - k, |i, j| x[(i, k + j)]);
    let options = NestedFTestOptions::default().with_intercept(kwargs.with_intercept);
    let r = if x.nrows() > 0 {
        nested_f_test(&x_reduced, &x_full, &y, &options).ok()
    } else {
        None
    };
    nested_f_test_output(r)
}

/// Kwargs of `pl_nested_f_test_indices`.
#[derive(Deserialize, Clone, Debug)]
pub struct NestedFTestIndicesKwargs {
    /// 0-based indices (into the full-model columns) of the reduced model's
    /// columns; empty for the intercept-only model.
    pub reduced: Vec<usize>,
    /// Fit both models with an intercept.
    #[serde(default = "default_true")]
    pub with_intercept: bool,
}

/// Public Rust-callable variant of `ps.nested_f_test(y, reduced=[indices],
/// full=[...])` (anofox-regression `nested_f_test_indices`): the reduced
/// model is the subset `reduced` of the full-model columns, so the models are
/// nested by construction.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = full-model columns.
/// Invalid (out-of-range or repeated) indices raise.
pub fn nested_f_test_indices_fit(
    inputs: &[Series],
    kwargs: &NestedFTestIndicesKwargs,
) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return Err(polars_err!(
            ComputeError: "nested_f_test: expected y and at least one full-model column"
        ));
    }
    let p = inputs.len() - 1;
    for (k, &j) in kwargs.reduced.iter().enumerate() {
        if j >= p || kwargs.reduced[..k].contains(&j) {
            return Err(polars_err!(
                ComputeError: "nested_f_test: reduced index {} is out of range or repeated ({} full-model columns)",
                j,
                p
            ));
        }
    }
    let (x, y) = complete_cases(inputs, 1)?;
    let options = NestedFTestOptions::default().with_intercept(kwargs.with_intercept);
    let r = if x.nrows() > 0 {
        nested_f_test_indices(&x, &y, &kwargs.reduced, &options).ok()
    } else {
        None
    };
    nested_f_test_output(r)
}

/// Nested-model F test with the reduced model given as column indices.
/// inputs[0] = y, inputs[1..] = full-model columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=nested_f_test_output_dtype)]
fn pl_nested_f_test_indices(
    inputs: &[Series],
    kwargs: NestedFTestIndicesKwargs,
) -> PolarsResult<Series> {
    nested_f_test_indices_fit(inputs, &kwargs)
}

fn nested_f_test_output(r: Option<NestedFTest>) -> PolarsResult<Series> {
    let u32_opt = |v: Option<usize>| Series::new("".into(), [v.map(|v| v as u32)]);
    let fields = [
        Series::new(
            "f_statistic".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.f_statistic)],
        ),
        u32_opt(r.as_ref().map(|r| r.df1)).with_name("df1".into()),
        u32_opt(r.as_ref().map(|r| r.df2)).with_name("df2".into()),
        Series::new(
            "p_value".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.p_value)],
        ),
        Series::new(
            "rss_reduced".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.rss_reduced)],
        ),
        Series::new(
            "rss_full".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.rss_full)],
        ),
        Series::new(
            "adj_r_squared_reduced".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.adj_r_squared_reduced)],
        ),
        Series::new(
            "adj_r_squared_full".into(),
            [r.as_ref().map_or(f64::NAN, |r| r.adj_r_squared_full)],
        ),
        u32_opt(r.as_ref().map(|r| r.n_observations)).with_name("n_observations".into()),
    ];
    StructChunked::from_series("nested_f_test".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Nested-model F test expression.
/// inputs[0] = y, inputs[1..1+n_reduced] = reduced columns, rest = full columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=nested_f_test_output_dtype)]
fn pl_nested_f_test(inputs: &[Series], kwargs: NestedFTestKwargs) -> PolarsResult<Series> {
    nested_f_test_fit(inputs, &kwargs)
}

// ============================================================================
// ANOVA table
// ============================================================================

/// Kwargs of `pl_anova_table`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct AnovaTableKwargs {
    /// `"I"` (sequential, R `anova(lm)`) or `"II"` (partial, `car::Anova(type = 2)`).
    pub anova_type: String,
    /// Fit every model with an intercept.
    pub with_intercept: bool,
    /// Optional grouping of the x columns into terms (0-based column indices
    /// per term, a partition of the columns); `None` makes every column its
    /// own term.
    pub terms: Option<Vec<Vec<usize>>>,
    /// Optional term names (one per term); default `"x{j}"` / `"term{k}"`.
    pub term_names: Option<Vec<String>>,
}

impl Default for AnovaTableKwargs {
    fn default() -> Self {
        Self {
            anova_type: "I".to_string(),
            with_intercept: true,
            terms: None,
            term_names: None,
        }
    }
}

/// Output dtype of `pl_anova_table`: per-term lists plus the residual row.
#[cfg(feature = "python")]
fn anova_table_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "anova_table".into(),
        DataType::Struct(vec![
            Field::new("term".into(), list(DataType::String)),
            Field::new("df".into(), list(DataType::UInt32)),
            Field::new("sum_sq".into(), list(DataType::Float64)),
            Field::new("mean_sq".into(), list(DataType::Float64)),
            Field::new("f_statistic".into(), list(DataType::Float64)),
            Field::new("p_value".into(), list(DataType::Float64)),
            Field::new("residual_df".into(), DataType::UInt32),
            Field::new("residual_sum_sq".into(), DataType::Float64),
            Field::new("residual_mean_sq".into(), DataType::Float64),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.anova_table`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = x columns. Every F test
/// uses the residual mean square of the full model. Invalid `terms` raise; a
/// failed fit gives empty lists and NaN / null residual fields.
pub fn anova_table_fit(inputs: &[Series], kwargs: &AnovaTableKwargs) -> PolarsResult<Series> {
    anova_table_fit_with(inputs, kwargs, &AnovaTableToleranceKwargs::default())
}

/// Additional kwargs of `pl_anova_table`: the rank tolerance of the fits.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct AnovaTableToleranceKwargs {
    /// Relative rank tolerance of the QR fits (anofox-regression
    /// `AnovaTableOptions::rank_tolerance`, default `1e-10`): a column whose
    /// pivot is below it is aliased and adds no degree of freedom.
    pub rank_tolerance: f64,
}

impl Default for AnovaTableToleranceKwargs {
    fn default() -> Self {
        Self {
            rank_tolerance: 1e-10,
        }
    }
}

/// Every kwarg of the `pl_anova_table` shim.
#[derive(Deserialize, Clone, Debug, Default)]
pub struct AnovaTableShimKwargs {
    /// Table options.
    #[serde(flatten)]
    pub base: AnovaTableKwargs,
    /// Rank tolerance.
    #[serde(flatten)]
    pub tolerance: AnovaTableToleranceKwargs,
}

/// Additive variant of [`anova_table_fit`] taking the rank tolerance. Same
/// input contract.
pub fn anova_table_fit_with(
    inputs: &[Series],
    kwargs: &AnovaTableKwargs,
    tolerance: &AnovaTableToleranceKwargs,
) -> PolarsResult<Series> {
    if !(tolerance.rank_tolerance.is_finite() && tolerance.rank_tolerance >= 0.0) {
        return Err(polars_err!(
            ComputeError: "anova_table: rank_tolerance must be finite and >= 0, got {}",
            tolerance.rank_tolerance
        ));
    }
    if inputs.len() < 2 {
        return Err(polars_err!(ComputeError: "anova_table: expected y and at least one x column"));
    }
    let anova_type = match kwargs.anova_type.to_ascii_uppercase().as_str() {
        "I" | "1" => AnovaType::I,
        "II" | "2" => AnovaType::II,
        other => {
            return Err(polars_err!(
                ComputeError: "anova_table: unknown anova_type '{}' (expected 'I' or 'II')",
                other
            ))
        }
    };
    let p = inputs.len() - 1;
    let n_terms = kwargs.terms.as_ref().map_or(p, |t| t.len());
    let names: Vec<String> = match &kwargs.term_names {
        Some(n) if n.len() == n_terms => n.clone(),
        Some(n) => {
            return Err(polars_err!(
                ComputeError: "anova_table: {} term name(s) for {} term(s)",
                n.len(),
                n_terms
            ))
        }
        None if kwargs.terms.is_some() => (0..n_terms).map(|k| format!("term{k}")).collect(),
        None => (0..n_terms).map(|k| format!("x{k}")).collect(),
    };
    let (x, y) = complete_cases(inputs, 1)?;
    let options = AnovaTableOptions::default()
        .anova_type(anova_type)
        .with_intercept(kwargs.with_intercept)
        .rank_tolerance(tolerance.rank_tolerance);
    let table = match anova_table(&x, &y, kwargs.terms.as_deref(), &options) {
        Ok(t) => Some(t),
        Err(anofox_regression::inference::AnovaTableError::InvalidTerms(m)) => {
            return Err(polars_err!(ComputeError: "anova_table: invalid terms: {}", m))
        }
        Err(_) => None,
    };
    let list_f64 =
        |name: &str, v: Vec<f64>| Series::new(name.into(), [Series::new("item".into(), v)]);
    let (term, df, ss, ms, f, pv) = match &table {
        Some(t) => (
            t.terms.iter().map(|r| names[r.term].clone()).collect(),
            t.terms.iter().map(|r| r.df as u32).collect(),
            t.terms.iter().map(|r| r.sum_sq).collect(),
            t.terms.iter().map(|r| r.mean_sq).collect(),
            t.terms.iter().map(|r| r.f_statistic).collect(),
            t.terms.iter().map(|r| r.p_value).collect(),
        ),
        None => (vec![], vec![], vec![], vec![], vec![], vec![]),
    };
    let term: Vec<String> = term;
    let df: Vec<u32> = df;
    let fields = [
        Series::new("term".into(), [Series::new("item".into(), term)]),
        Series::new("df".into(), [Series::new("item".into(), df)]),
        list_f64("sum_sq", ss),
        list_f64("mean_sq", ms),
        list_f64("f_statistic", f),
        list_f64("p_value", pv),
        Series::new(
            "residual_df".into(),
            [table.as_ref().map(|t| t.residual_df as u32)],
        ),
        Series::new(
            "residual_sum_sq".into(),
            [table.as_ref().map_or(f64::NAN, |t| t.residual_sum_sq)],
        ),
        Series::new(
            "residual_mean_sq".into(),
            [table.as_ref().map_or(f64::NAN, |t| t.residual_mean_sq)],
        ),
        Series::new(
            "n_observations".into(),
            [table.as_ref().map(|t| t.n_observations as u32)],
        ),
    ];
    StructChunked::from_series("anova_table".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Per-term ANOVA table expression (type I or II sums of squares).
/// inputs[0] = y, inputs[1..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=anova_table_output_dtype)]
fn pl_anova_table(inputs: &[Series], kwargs: AnovaTableShimKwargs) -> PolarsResult<Series> {
    anova_table_fit_with(inputs, &kwargs.base, &kwargs.tolerance)
}

// ============================================================================
// Belsley-Kuh-Welsch variance-decomposition proportions
// ============================================================================

/// Kwargs of `pl_variance_decomposition`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct VarianceDecompositionKwargs {
    /// Include the intercept column in the design.
    pub with_intercept: bool,
}

impl Default for VarianceDecompositionKwargs {
    fn default() -> Self {
        Self {
            with_intercept: true,
        }
    }
}

/// Output dtype of `pl_variance_decomposition`.
#[cfg(feature = "python")]
fn variance_decomposition_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "variance_decomposition".into(),
        DataType::Struct(vec![
            Field::new("eigenvalue".into(), list(DataType::Float64)),
            Field::new("condition_index".into(), list(DataType::Float64)),
            Field::new("proportions".into(), list(list(DataType::Float64))),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.variance_decomposition`.
///
/// Input contract: `inputs` = x columns (complete cases). Belsley, Kuh &
/// Welsch (1980) on the unit-column-length design (with the intercept column
/// when `with_intercept`): per component `k` (decreasing singular value),
/// `eigenvalue` = `d_k²`, `condition_index` = `d_max / d_k` and
/// `proportions[k][j]` = share of the variance of coefficient `j` (intercept
/// first) associated with component `k` — the rows of
/// `olsrr::ols_eigen_cindex` / `perturb::colldiag`.
pub fn variance_decomposition_fit(
    inputs: &[Series],
    kwargs: &VarianceDecompositionKwargs,
) -> PolarsResult<Series> {
    if inputs.is_empty() {
        return Err(polars_err!(
            ComputeError: "variance_decomposition: expected at least one x column"
        ));
    }
    let xs: Vec<Float64Chunked> = inputs
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<Vec<_>>>()?;
    let rows: Vec<usize> = (0..xs[0].len())
        .filter(|&i| xs.iter().all(|c| c.get(i).is_some_and(f64::is_finite)))
        .collect();
    let x = Mat::from_fn(rows.len(), xs.len(), |r, j| {
        xs[j].get(rows[r]).unwrap_or(f64::NAN)
    });
    let (eig, ci, props) = if x.nrows() > 0 {
        let diag = condition_diagnostic(&x, kwargs.with_intercept);
        let pi = variance_decomposition_proportions(&x, kwargs.with_intercept);
        let eig: Vec<f64> = diag.singular_values.iter().map(|d| d * d).collect();
        let props: Vec<Vec<f64>> = (0..pi.ncols())
            .map(|k| (0..pi.nrows()).map(|j| pi[(j, k)]).collect())
            .collect();
        (eig, diag.condition_indices, props)
    } else {
        (vec![], vec![], vec![])
    };
    let inner: Vec<Series> = props
        .into_iter()
        .map(|row| Series::new("item".into(), row))
        .collect();
    let props_s = Series::new("item".into(), inner);
    let fields = [
        Series::new("eigenvalue".into(), [Series::new("item".into(), eig)]),
        Series::new("condition_index".into(), [Series::new("item".into(), ci)]),
        Series::new("proportions".into(), [props_s]),
        Series::new("n_observations".into(), [x.nrows() as u32]),
    ];
    StructChunked::from_series("variance_decomposition".into(), 1, fields.iter())
        .map(|ca| ca.into_series())
}

/// BKW variance-decomposition proportions expression. inputs = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=variance_decomposition_output_dtype)]
fn pl_variance_decomposition(
    inputs: &[Series],
    kwargs: VarianceDecompositionKwargs,
) -> PolarsResult<Series> {
    variance_decomposition_fit(inputs, &kwargs)
}
