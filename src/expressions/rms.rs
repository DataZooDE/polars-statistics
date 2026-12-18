//! rms-style term inference: Wald chunk tests per term (`rms::anova`) and fast
//! backward step-down (`rms::fastbw`), backed by `anofox_regression::inference`.
//!
//! The term structure comes from `ps.Terms.rms_kwargs()` as plain kwargs
//! ([`RmsTermKwargs`]). The design keeps the formula order, while upstream's
//! `TermMap` needs main effects before the interactions built from them, so
//! [`rms_terms`] adds the main effects first and records the column
//! permutation; coefficients and covariances are reordered before the call and
//! results are mapped back to the formula's term names.

use anofox_regression::design::TermMap;
use anofox_regression::inference::{
    anova, fastbw, AnovaOptions, AnovaRowKind, StepRule, StepType, WaldAnovaTable, WaldDistribution,
};
use anofox_regression::solvers::{FittedRegressor, LogisticRegressor, OlsRegressor, Regressor};
use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

/// Term structure of a design, as produced by `ps.Terms.rms_kwargs()`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RmsTermKwargs {
    /// Term names, in formula order.
    pub term_names: Vec<String>,
    /// 0-based design columns of each term (intercept excluded).
    pub term_columns: Vec<Vec<usize>>,
    /// Per term and column: part of the term's nonlinear component.
    pub term_nonlinear: Vec<Vec<bool>>,
    /// For an interaction, the positions of its two parent terms; `None` for
    /// a main effect.
    pub term_interaction: Vec<Option<Vec<usize>>>,
    /// For an interaction of two splines: rms `%ia%` (no doubly nonlinear
    /// columns).
    pub term_restricted: Vec<bool>,
}

/// An upstream `TermMap` for a design in formula order.
#[derive(Debug, Clone)]
pub struct RmsTerms {
    /// The term map (main effects first, then interactions).
    pub map: TermMap,
    /// `perm[k]` = design column of `TermMap` column `k`.
    pub perm: Vec<usize>,
    /// `term_index[t]` = formula term of `TermMap` term `t`.
    pub term_index: Vec<usize>,
    /// Term names, in formula order.
    pub names: Vec<String>,
}

/// Build the upstream `TermMap` for a design with `p` slope columns.
pub fn rms_terms(spec: &RmsTermKwargs, p: usize) -> Result<RmsTerms, String> {
    let n = spec.term_names.len();
    if n == 0 {
        return Err("no terms given (pass terms=ps.terms(formula))".into());
    }
    if spec.term_columns.len() != n
        || spec.term_nonlinear.len() != n
        || spec.term_interaction.len() != n
    {
        return Err(
            "term_names, term_columns, term_nonlinear and term_interaction \
                    must have one entry per term"
                .into(),
        );
    }
    let total: usize = spec.term_columns.iter().map(Vec::len).sum();
    if total != p {
        return Err(format!(
            "the terms have {total} design columns, but the coefficients have {p} slopes \
             (check n_intercepts and that beta follows Terms.column_names)"
        ));
    }
    let mut seen = vec![false; p];
    for (t, cols) in spec.term_columns.iter().enumerate() {
        if cols.is_empty() || cols.len() != spec.term_nonlinear[t].len() {
            return Err(format!(
                "term '{}': columns and nonlinear flags must be non-empty and of equal length",
                spec.term_names[t]
            ));
        }
        for &c in cols {
            if c >= p || seen[c] {
                return Err(format!(
                    "term '{}': column {c} is out of range or used twice ({p} design columns)",
                    spec.term_names[t]
                ));
            }
            seen[c] = true;
        }
    }
    if seen.iter().any(|s| !s) {
        return Err(format!(
            "the terms cover {} of the {p} design columns",
            seen.iter().filter(|s| **s).count()
        ));
    }
    let mut map = TermMap::new();
    let mut perm = Vec::with_capacity(p);
    let mut term_index = Vec::with_capacity(n);
    let mut position = vec![usize::MAX; n];
    for t in (0..n).filter(|&t| spec.term_interaction[t].is_none()) {
        position[t] = map.add_main(&spec.term_names[t], &spec.term_nonlinear[t]);
        perm.extend_from_slice(&spec.term_columns[t]);
        term_index.push(t);
    }
    for t in (0..n).filter(|&t| spec.term_interaction[t].is_some()) {
        let parents = spec.term_interaction[t].as_deref().unwrap_or(&[]);
        let [a, b] = parents else {
            return Err(format!(
                "term '{}': an interaction needs exactly two parent terms",
                spec.term_names[t]
            ));
        };
        let (pa, pb) = match (position.get(*a), position.get(*b)) {
            (Some(&pa), Some(&pb)) if pa != usize::MAX && pb != usize::MAX => (pa, pb),
            _ => {
                return Err(format!(
                    "term '{}': its parents must be main-effect terms",
                    spec.term_names[t]
                ))
            }
        };
        let restricted = spec.term_restricted.get(t).copied().unwrap_or(false);
        let k = map
            .add_interaction(pa, pb, restricted)
            .map_err(|e| format!("term '{}': {e:?}", spec.term_names[t]))?;
        let width = map.terms()[k].columns.len();
        if width != spec.term_columns[t].len() {
            return Err(format!(
                "term '{}' has {} columns, but the interaction of its parents has {width}",
                spec.term_names[t],
                spec.term_columns[t].len()
            ));
        }
        perm.extend_from_slice(&spec.term_columns[t]);
        term_index.push(t);
    }
    Ok(RmsTerms {
        map,
        perm,
        term_index,
        names: spec.term_names.clone(),
    })
}

impl RmsTerms {
    /// Formula name of `TermMap` term `t`.
    fn name(&self, t: usize) -> &str {
        &self.names[self.term_index[t]]
    }

    /// Reorder a coefficient vector (`lead` leading intercepts, then the
    /// slopes in design order) into `TermMap` order.
    fn permute_beta(&self, beta: &Col<f64>, lead: usize) -> Col<f64> {
        Col::from_fn(lead + self.perm.len(), |i| {
            if i < lead {
                beta[i]
            } else {
                beta[lead + self.perm[i - lead]]
            }
        })
    }

    /// Reorder a covariance matrix like [`Self::permute_beta`].
    fn permute_vcov(&self, vcov: &Mat<f64>, lead: usize) -> Mat<f64> {
        let idx = |i: usize| {
            if i < lead {
                i
            } else {
                lead + self.perm[i - lead]
            }
        };
        let m = lead + self.perm.len();
        Mat::from_fn(m, m, |i, j| vcov[(idx(i), idx(j))])
    }

    /// Undo [`Self::permute_beta`].
    fn unpermute_beta(&self, beta: &[f64], lead: usize) -> Vec<f64> {
        let mut out = beta.to_vec();
        for (k, &d) in self.perm.iter().enumerate() {
            out[lead + d] = beta[lead + k];
        }
        out
    }
}

/// snake_case name of an anova row kind.
pub fn anova_row_kind(kind: AnovaRowKind) -> &'static str {
    match kind {
        AnovaRowKind::MainEffect => "main_effect",
        AnovaRowKind::CombinedEffect => "combined_effect",
        AnovaRowKind::Interaction => "interaction",
        AnovaRowKind::CombinedInteractions => "combined_interactions",
        AnovaRowKind::Nonlinear => "nonlinear",
        AnovaRowKind::NonlinearInteraction => "nonlinear_interaction",
        AnovaRowKind::DoublyNonlinearInteraction => "doubly_nonlinear_interaction",
        AnovaRowKind::NonlinearInteractionFirst => "nonlinear_interaction_first",
        AnovaRowKind::NonlinearInteractionSecond => "nonlinear_interaction_second",
        AnovaRowKind::TotalNonlinear => "total_nonlinear",
        AnovaRowKind::TotalInteraction => "total_interaction",
        AnovaRowKind::TotalNonlinearInteraction => "total_nonlinear_interaction",
        AnovaRowKind::Total => "total",
        _ => "other",
    }
}

/// One rms anova row with the formula term name resolved.
#[derive(Debug, Clone)]
pub struct WaldAnovaRow {
    /// rms label, e.g. `"x1  (Factor+Higher Order Factors)"`, `" Nonlinear"`.
    pub label: String,
    /// snake_case row kind ([`anova_row_kind`]).
    pub kind: &'static str,
    /// Formula term the row belongs to, if any.
    pub term: Option<String>,
    /// Degrees of freedom.
    pub df: usize,
    /// Wald χ².
    pub chi_square: f64,
    /// `χ² / df` for an F test.
    pub f_statistic: Option<f64>,
    /// p-value from the reference distribution.
    pub p_value: f64,
    /// Partial sum of squares (with `sigma2`).
    pub partial_ss: Option<f64>,
}

/// The rows of a Wald anova and, with `sigma2`, the error row
/// `(residual d.f., SS, MS)`.
#[derive(Debug, Clone)]
pub struct WaldAnovaResult {
    /// Rows in rms order.
    pub rows: Vec<WaldAnovaRow>,
    /// `(residual d.f., SS, MS)` when `sigma2` was given.
    pub error: Option<(f64, f64, f64)>,
}

/// Wald anova of slope coefficients in design order.
///
/// `beta` / `vcov` hold the slopes only (no intercept), in the column order of
/// the design described by `spec`. `sigma2` adds partial sums of squares and
/// the error row, as `anova.rms(ss = TRUE)`.
pub fn wald_anova_rows(
    beta: &Col<f64>,
    vcov: &Mat<f64>,
    spec: &RmsTermKwargs,
    dist: WaldDistribution,
    sigma2: Option<f64>,
) -> Result<WaldAnovaResult, String> {
    let p = beta.nrows();
    if vcov.nrows() != p || vcov.ncols() != p {
        return Err(format!(
            "vcov must be {p} x {p} to match beta, got {} x {}",
            vcov.nrows(),
            vcov.ncols()
        ));
    }
    let terms = rms_terms(spec, p)?;
    let b = terms.permute_beta(beta, 0);
    let v = terms.permute_vcov(vcov, 0);
    let options = AnovaOptions::default().distribution(dist).sigma2(sigma2);
    let table: WaldAnovaTable =
        anova(&b, &v, &terms.map, &options).map_err(|e| format!("{e:?}"))?;
    let rows = table
        .rows
        .iter()
        .map(|r| WaldAnovaRow {
            label: r.label.clone(),
            kind: anova_row_kind(r.kind),
            term: r.term.map(|t| terms.name(t).to_string()),
            df: r.test.df,
            chi_square: r.test.chi_square,
            f_statistic: r.test.f,
            p_value: r.test.p_value,
            partial_ss: r.partial_ss,
        })
        .collect();
    Ok(WaldAnovaResult {
        rows,
        error: table.error,
    })
}

/// One deletion step of [`fastbw_steps`].
#[derive(Debug, Clone)]
pub struct FastbwStep {
    /// Formula name of the deleted term.
    pub term: String,
    /// Wald χ² of the term.
    pub chi_square: f64,
    /// Its degrees of freedom.
    pub df: usize,
    /// Its p-value.
    pub p_value: f64,
    /// χ² of all terms deleted so far.
    pub residual_chi_square: f64,
    /// Their degrees of freedom.
    pub residual_df: usize,
    /// Their p-value.
    pub residual_p_value: f64,
    /// `residual χ² - k * residual df`.
    pub aic: f64,
}

/// Result of [`fastbw_steps`] with formula term names.
#[derive(Debug, Clone)]
pub struct FastbwResult {
    /// Deleted terms in deletion order.
    pub deleted: Vec<FastbwStep>,
    /// Kept terms, in formula order.
    pub kept: Vec<String>,
    /// Coefficients after deletion (intercepts first, then design order; 0 for
    /// deleted columns).
    pub coefficients: Vec<f64>,
    /// Their covariance (same layout; zeros for deleted columns).
    pub vcov: Mat<f64>,
}

/// Parse the rms `fastbw` rule and type.
pub fn fastbw_rule(
    rule: &str,
    kind: &str,
    sls: f64,
    aics: f64,
    k_aic: f64,
) -> Result<(StepRule, StepType), String> {
    let rule = match rule.to_ascii_lowercase().as_str() {
        "aic" => StepRule::Aic {
            k: k_aic,
            threshold: aics,
        },
        "p" => StepRule::P { sls },
        other => return Err(format!("unknown rule '{other}' (expected 'aic' or 'p')")),
    };
    let kind = match kind.to_ascii_lowercase().as_str() {
        "residual" => StepType::Residual,
        "individual" => StepType::Individual,
        other => {
            return Err(format!(
                "unknown type '{other}' (expected 'residual' or 'individual')"
            ))
        }
    };
    Ok((rule, kind))
}

/// Fast backward step-down on a fit's coefficients: `beta` / `vcov` hold
/// `n_intercepts` intercepts first, then the slopes in design order.
pub fn fastbw_steps(
    beta: &Col<f64>,
    vcov: &Mat<f64>,
    n_intercepts: usize,
    spec: &RmsTermKwargs,
    rule: StepRule,
    kind: StepType,
) -> Result<FastbwResult, String> {
    let m = beta.nrows();
    if vcov.nrows() != m || vcov.ncols() != m {
        return Err(format!(
            "vcov must be {m} x {m} to match beta, got {} x {}",
            vcov.nrows(),
            vcov.ncols()
        ));
    }
    if n_intercepts > m {
        return Err(format!(
            "n_intercepts ({n_intercepts}) exceeds len(beta) ({m})"
        ));
    }
    let terms = rms_terms(spec, m - n_intercepts)?;
    let b = terms.permute_beta(beta, n_intercepts);
    let v = terms.permute_vcov(vcov, n_intercepts);
    let s = fastbw(&b, &v, n_intercepts, &terms.map, rule, kind);
    let deleted = s
        .deleted
        .iter()
        .map(|d| FastbwStep {
            term: terms.name(d.term).to_string(),
            chi_square: d.chisq,
            df: d.df,
            p_value: d.p_value,
            residual_chi_square: d.residual_chisq,
            residual_df: d.residual_df,
            residual_p_value: d.residual_p,
            aic: d.aic,
        })
        .collect();
    let mut kept_formula: Vec<usize> = s.kept_terms.iter().map(|&t| terms.term_index[t]).collect();
    kept_formula.sort_unstable();
    let kept = kept_formula
        .iter()
        .map(|&t| spec.term_names[t].clone())
        .collect();
    let coefficients = terms.unpermute_beta(&s.coefficients, n_intercepts);
    let idx = |i: usize| {
        if i < n_intercepts {
            i
        } else {
            n_intercepts + terms.perm[i - n_intercepts]
        }
    };
    let mut vcov_out = Mat::<f64>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            vcov_out[(idx(i), idx(j))] = s.vcov[(i, j)];
        }
    }
    Ok(FastbwResult {
        deleted,
        kept,
        coefficients,
        vcov: vcov_out,
    })
}

// ============================================================================
// Model fits (intercept first)
// ============================================================================

/// A fit's coefficients (intercept first) and covariance, plus the residual
/// degrees of freedom and mean square of an OLS fit.
pub(crate) struct ModelFit {
    pub(crate) beta: Col<f64>,
    pub(crate) vcov: Mat<f64>,
    pub(crate) df_residual: Option<f64>,
    pub(crate) sigma2: Option<f64>,
    pub(crate) n: usize,
}

/// Complete-case design: `y` from `inputs[0]`, x columns from `inputs[1..]`.
pub(crate) fn complete_cases(inputs: &[Series]) -> PolarsResult<(Mat<f64>, Col<f64>)> {
    let y = super::inputs::as_f64(&inputs[0])?;
    let xs: Vec<Float64Chunked> = inputs[1..]
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<Vec<_>>>()?;
    let rows: Vec<usize> = (0..y.len())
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

fn fit_model(inputs: &[Series], model: &str, what: &str) -> PolarsResult<Option<ModelFit>> {
    if inputs.len() < 2 {
        return Err(polars_err!(ComputeError: "{}: expected y and at least one x column", what));
    }
    let (x, y) = complete_cases(inputs)?;
    fit_xy(&x, &y, model, what)
}

/// Fit `model` (`"ols"` or `"logistic"`) with an intercept on the design `x`.
/// `None` when the fit fails or has too few rows.
pub(crate) fn fit_xy(
    x: &Mat<f64>,
    y: &Col<f64>,
    model: &str,
    what: &str,
) -> PolarsResult<Option<ModelFit>> {
    let n = x.nrows();
    let p = x.ncols();
    if n <= p + 1 {
        return Ok(None);
    }
    let with_intercept = |intercept: Option<f64>, coef: &Col<f64>| {
        Col::from_fn(p + 1, |j| {
            if j == 0 {
                intercept.unwrap_or(f64::NAN)
            } else {
                coef[j - 1]
            }
        })
    };
    match model.to_ascii_lowercase().as_str() {
        "ols" => {
            let Ok(fit) = OlsRegressor::builder()
                .with_intercept(true)
                .compute_inference(true)
                .build()
                .fit(x, y)
            else {
                return Ok(None);
            };
            let Some(vcov) = fit.vcov() else {
                return Ok(None);
            };
            let r = fit.result();
            Ok(Some(ModelFit {
                beta: with_intercept(r.intercept, &r.coefficients),
                vcov,
                df_residual: Some(r.residual_df() as f64),
                sigma2: Some(r.mse),
                n,
            }))
        }
        "logistic" | "lrm" => {
            if (0..n).any(|i| y[i] != 0.0 && y[i] != 1.0) {
                return Err(polars_err!(
                    ComputeError: "{}: model='logistic' needs a 0 / 1 response", what
                ));
            }
            let Ok(fit) = LogisticRegressor::builder()
                .with_intercept(true)
                .compute_inference(true)
                .build()
                .fit(x, y)
            else {
                return Ok(None);
            };
            let Some(vcov) = fit.vcov() else {
                return Ok(None);
            };
            Ok(Some(ModelFit {
                beta: with_intercept(fit.intercept(), fit.coefficients()),
                vcov,
                df_residual: None,
                sigma2: None,
                n,
            }))
        }
        other => Err(polars_err!(
            ComputeError: "{}: unknown model '{}' (expected 'ols' or 'logistic')", what, other
        )),
    }
}

/// Wrap one series as a single-row list column.
fn wrap_list(name: &str, inner: Series) -> Series {
    Series::new(name.into(), [inner])
}

fn list_series<T>(name: &str, values: Vec<T>) -> Series
where
    Series: NamedFrom<Vec<T>, [T]>,
{
    wrap_list(name, Series::new("item".into(), values))
}

// ============================================================================
// wald_anova expression
// ============================================================================

/// Kwargs of `pl_wald_anova`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct WaldAnovaKwargs {
    /// `"ols"` (F tests, sums of squares) or `"logistic"` (χ² tests).
    pub model: String,
    /// OLS only: `"F"` (rms default) or `"Chisq"`.
    pub test: String,
    /// Term structure.
    #[serde(flatten)]
    pub terms: RmsTermKwargs,
}

impl Default for WaldAnovaKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            test: "F".into(),
            terms: RmsTermKwargs::default(),
        }
    }
}

/// Output dtype of `pl_wald_anova`.
#[cfg(feature = "python")]
fn wald_anova_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "wald_anova".into(),
        DataType::Struct(vec![
            Field::new("label".into(), list(DataType::String)),
            Field::new("kind".into(), list(DataType::String)),
            Field::new("term".into(), list(DataType::String)),
            Field::new("df".into(), list(DataType::UInt32)),
            Field::new("chi_square".into(), list(DataType::Float64)),
            Field::new("f_statistic".into(), list(DataType::Float64)),
            Field::new("p_value".into(), list(DataType::Float64)),
            Field::new("partial_ss".into(), list(DataType::Float64)),
            Field::new("df_residual".into(), DataType::Float64),
            Field::new("error_ss".into(), DataType::Float64),
            Field::new("error_ms".into(), DataType::Float64),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.wald_anova`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = the design columns of
/// `kwargs.terms`. Fits the model with an intercept on the complete cases and
/// returns rms `anova` rows as parallel lists; a failed fit gives empty lists.
pub fn wald_anova_fit(inputs: &[Series], kwargs: &WaldAnovaKwargs) -> PolarsResult<Series> {
    let what = "wald_anova";
    let fit = fit_model(inputs, &kwargs.model, what)?;
    let is_ols = kwargs.model.eq_ignore_ascii_case("ols");
    let use_f = match kwargs.test.to_ascii_lowercase().as_str() {
        "f" => is_ols,
        "chisq" => false,
        other => {
            return Err(polars_err!(
                ComputeError: "{}: unknown test '{}' (expected 'F' or 'Chisq')", what, other
            ))
        }
    };
    if kwargs.test.eq_ignore_ascii_case("f") && !is_ols && fit.is_some() {
        return Err(polars_err!(ComputeError: "{}: test='F' needs model='ols'", what));
    }
    let p = inputs.len() - 1;
    // Validate the term structure even when the fit fails.
    rms_terms(&kwargs.terms, p).map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let mut result = None;
    if let Some(fit) = &fit {
        let slopes = Col::from_fn(p, |j| fit.beta[j + 1]);
        let vcov = Mat::from_fn(p, p, |i, j| fit.vcov[(i + 1, j + 1)]);
        let dist = match (use_f, fit.df_residual) {
            (true, Some(d)) => WaldDistribution::F { df_residual: d },
            _ => WaldDistribution::ChiSquare,
        };
        result = wald_anova_rows(&slopes, &vcov, &kwargs.terms, dist, fit.sigma2).ok();
    }
    let rows = result.as_ref().map_or(&[][..], |r| r.rows.as_slice());
    let error = result.as_ref().and_then(|r| r.error);
    let fields = [
        list_series("label", rows.iter().map(|r| r.label.clone()).collect()),
        list_series("kind", rows.iter().map(|r| r.kind.to_string()).collect()),
        Series::new(
            "term".into(),
            [Series::new(
                "item".into(),
                rows.iter().map(|r| r.term.clone()).collect::<Vec<_>>(),
            )],
        ),
        list_series("df", rows.iter().map(|r| r.df as u32).collect()),
        list_series("chi_square", rows.iter().map(|r| r.chi_square).collect()),
        Series::new(
            "f_statistic".into(),
            [Series::new(
                "item".into(),
                rows.iter().map(|r| r.f_statistic).collect::<Vec<_>>(),
            )],
        ),
        list_series("p_value", rows.iter().map(|r| r.p_value).collect()),
        Series::new(
            "partial_ss".into(),
            [Series::new(
                "item".into(),
                rows.iter().map(|r| r.partial_ss).collect::<Vec<_>>(),
            )],
        ),
        Series::new(
            "df_residual".into(),
            [fit.as_ref()
                .and_then(|f| if use_f { f.df_residual } else { None })],
        ),
        Series::new("error_ss".into(), [error.map(|e| e.1)]),
        Series::new("error_ms".into(), [error.map(|e| e.2)]),
        Series::new("n_observations".into(), [fit.as_ref().map(|f| f.n as u32)]),
    ];
    StructChunked::from_series("wald_anova".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `anova` Wald chunk tests per term. inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=wald_anova_output_dtype)]
fn pl_wald_anova(inputs: &[Series], kwargs: WaldAnovaKwargs) -> PolarsResult<Series> {
    wald_anova_fit(inputs, &kwargs)
}

// ============================================================================
// fastbw expression
// ============================================================================

/// Kwargs of `pl_fastbw`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct FastbwKwargs {
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// `"aic"` (rms default) or `"p"`.
    pub rule: String,
    /// `"residual"` (rms default) or `"individual"`.
    #[serde(rename = "type")]
    pub step_type: String,
    /// Significance level to stay, for `rule = "p"`.
    pub sls: f64,
    /// AIC threshold, for `rule = "aic"`.
    pub aics: f64,
    /// AIC penalty per degree of freedom.
    pub k_aic: f64,
    /// Term structure.
    #[serde(flatten)]
    pub terms: RmsTermKwargs,
}

impl Default for FastbwKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            rule: "aic".into(),
            step_type: "residual".into(),
            sls: 0.05,
            aics: 0.0,
            k_aic: 2.0,
            terms: RmsTermKwargs::default(),
        }
    }
}

/// Output dtype of `pl_fastbw`.
#[cfg(feature = "python")]
fn fastbw_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "fastbw".into(),
        DataType::Struct(vec![
            Field::new("deleted".into(), list(DataType::String)),
            Field::new("chi_square".into(), list(DataType::Float64)),
            Field::new("df".into(), list(DataType::UInt32)),
            Field::new("p_value".into(), list(DataType::Float64)),
            Field::new("residual_chi_square".into(), list(DataType::Float64)),
            Field::new("residual_df".into(), list(DataType::UInt32)),
            Field::new("residual_p_value".into(), list(DataType::Float64)),
            Field::new("aic".into(), list(DataType::Float64)),
            Field::new("kept".into(), list(DataType::String)),
            Field::new("coefficients".into(), list(DataType::Float64)),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.fastbw`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = the design columns of
/// `kwargs.terms`. Fits the model with an intercept on the complete cases,
/// then deletes terms by rms `fastbw`; `coefficients` are intercept first,
/// in design order, 0 for deleted columns. A failed fit gives empty lists.
pub fn fastbw_fit(inputs: &[Series], kwargs: &FastbwKwargs) -> PolarsResult<Series> {
    let what = "fastbw";
    let (rule, kind) = fastbw_rule(
        &kwargs.rule,
        &kwargs.step_type,
        kwargs.sls,
        kwargs.aics,
        kwargs.k_aic,
    )
    .map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let p = inputs.len().saturating_sub(1);
    rms_terms(&kwargs.terms, p).map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let fit = fit_model(inputs, &kwargs.model, what)?;
    let res = match &fit {
        Some(f) => fastbw_steps(&f.beta, &f.vcov, 1, &kwargs.terms, rule, kind).ok(),
        None => None,
    };
    let deleted = res.as_ref().map_or(&[][..], |r| r.deleted.as_slice());
    let col = |f: fn(&FastbwStep) -> f64| deleted.iter().map(f).collect::<Vec<f64>>();
    let fields = [
        list_series("deleted", deleted.iter().map(|d| d.term.clone()).collect()),
        list_series("chi_square", col(|d| d.chi_square)),
        list_series("df", deleted.iter().map(|d| d.df as u32).collect()),
        list_series("p_value", col(|d| d.p_value)),
        list_series("residual_chi_square", col(|d| d.residual_chi_square)),
        list_series(
            "residual_df",
            deleted.iter().map(|d| d.residual_df as u32).collect(),
        ),
        list_series("residual_p_value", col(|d| d.residual_p_value)),
        list_series("aic", col(|d| d.aic)),
        list_series("kept", res.as_ref().map_or(vec![], |r| r.kept.clone())),
        list_series(
            "coefficients",
            res.as_ref().map_or(vec![], |r| r.coefficients.clone()),
        ),
        Series::new("n_observations".into(), [fit.as_ref().map(|f| f.n as u32)]),
    ];
    StructChunked::from_series("fastbw".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `fastbw` backward step-down. inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=fastbw_output_dtype)]
fn pl_fastbw(inputs: &[Series], kwargs: FastbwKwargs) -> PolarsResult<Series> {
    fastbw_fit(inputs, &kwargs)
}
