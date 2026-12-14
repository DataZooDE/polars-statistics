//! Regression model expressions for Polars.
//!
//! These expressions allow fitting regression models within group_by and over operations.

use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::diagnostics::{
    augment, augment_with, check_binary_separation, check_count_sparsity, compute_leverage,
    condition_diagnostic, cooks_distance, dffits, estimate_dispersion_deviance,
    estimate_dispersion_pearson, externally_studentized_residuals, generalized_vif_terms,
    high_leverage_points, high_vif_predictors, influential_cooks, influential_dffits,
    pearson_chi_squared, residual_outliers, standardized_deviance_residuals,
    standardized_pearson_residuals, standardized_residuals, studentized_residuals,
    variance_inflation_factor, Augment, ConditionSeverity, GvifTerm, ResidualType, SeparationCheck,
    SeparationType,
};
use anofox_regression::inference::{PredictSeOptions, PredictWithSe};
use anofox_regression::solvers::quantile_inference::{
    quantile_process, QuantileInference, QuantileSe,
};
use anofox_regression::solvers::{
    AidClassifier, AlmDistribution, AlmLoss, AlmRegressor, AnomalyType, BinomialRegressor,
    BlsRegressor, DemandDistribution, DemandType, ElasticNetRegressor, FittedRegressor,
    GammaRegressor, HuberRegressor, HuberScale, InformationCriterion, IsotonicRegressor,
    LinkFunction, LmDynamicRegressor, LogisticRegressor, NegativeBinomialRegressor, OlsRegressor,
    Penalty, PlsRegressor, PoissonRegressor, QuantileRegressor, Regressor, RidgeRegressor,
    RlsRegressor, TweedieRegressor, WlsRegressor,
};
use anofox_regression::utils::LM_ALIAS_TOLERANCE;
use anofox_regression::{HcType, IntervalType, LambdaScaling, SolverType, TweedieFamily};

/// Result type for build_xy_with_null_policy: (X_fit, y, valid_mask, X_pred)
type XyNullPolicyResult = (Mat<f64>, Col<f64>, Vec<bool>, Mat<f64>);

/// (residuals, leverage, mse, n_params, n_rows) from a fitted OLS used as
/// the foundation for per-row residual diagnostics.
type OlsResidualContext = (Col<f64>, Col<f64>, f64, usize, usize);

/// Parse a solver type string into a SolverType enum.
fn parse_solver_type(s: Option<&str>) -> Option<SolverType> {
    s.map(|v| match v {
        "svd" => SolverType::Svd,
        "cholesky" => SolverType::Cholesky,
        _ => SolverType::Qr,
    })
}

/// Parse an HC type string into an HcType enum.
fn parse_hc_type(s: Option<&str>) -> Option<HcType> {
    s.map(|v| match v {
        "hc0" => HcType::HC0,
        "hc2" => HcType::HC2,
        "hc3" => HcType::HC3,
        _ => HcType::HC1,
    })
}

// ============================================================================
// Output Type Definitions
// ============================================================================

/// Output type for linear regression models (OLS, Ridge, ElasticNet, WLS, RLS, BLS)
#[cfg(feature = "python")]
fn linear_regression_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("r_squared".into(), DataType::Float64),
        Field::new("adj_r_squared".into(), DataType::Float64),
        Field::new("mse".into(), DataType::Float64),
        Field::new("rmse".into(), DataType::Float64),
        Field::new("f_statistic".into(), DataType::Float64),
        Field::new("f_pvalue".into(), DataType::Float64),
        Field::new("aic".into(), DataType::Float64),
        Field::new("bic".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("regression".into(), DataType::Struct(fields)))
}

/// Output type for GLM models (Logistic, Poisson, NegBin, Tweedie, Probit, Cloglog)
#[cfg(feature = "python")]
fn glm_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("aic".into(), DataType::Float64),
        Field::new("bic".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("glm".into(), DataType::Struct(fields)))
}

/// Output type for Quantile regression
#[cfg(feature = "python")]
fn quantile_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("tau".into(), DataType::Float64),
        Field::new("pseudo_r_squared".into(), DataType::Float64),
        Field::new("check_loss".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("quantile".into(), DataType::Struct(fields)))
}

/// Output type for Isotonic regression
#[cfg(feature = "python")]
fn isotonic_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("r_squared".into(), DataType::Float64),
        Field::new("increasing".into(), DataType::Boolean),
        Field::new(
            "fitted_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("isotonic".into(), DataType::Struct(fields)))
}

/// Output type for condition number diagnostics
#[cfg(feature = "python")]
fn condition_number_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("condition_number".into(), DataType::Float64),
        Field::new("condition_number_xtx".into(), DataType::Float64),
        Field::new(
            "singular_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "condition_indices".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("severity".into(), DataType::String),
        Field::new("warning".into(), DataType::String),
    ];
    Ok(Field::new("condition".into(), DataType::Struct(fields)))
}

/// Output type for separation check diagnostics
#[cfg(feature = "python")]
fn separation_check_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("has_separation".into(), DataType::Boolean),
        Field::new(
            "separated_predictors".into(),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        Field::new(
            "separation_types".into(),
            DataType::List(Box::new(DataType::String)),
        ),
        Field::new("warning".into(), DataType::String),
    ];
    Ok(Field::new("separation".into(), DataType::Struct(fields)))
}

/// Output type for variance inflation factor (VIF) diagnostics.
#[cfg(feature = "python")]
fn vif_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("terms".into(), DataType::List(Box::new(DataType::String))),
        Field::new("vif".into(), DataType::List(Box::new(DataType::Float64))),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("vif".into(), DataType::Struct(fields)))
}

/// Output type for leverage (hat matrix diagonal) diagnostics.
#[cfg(feature = "python")]
fn leverage_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "leverage".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("leverage".into(), DataType::Struct(fields)))
}

/// Output type for Cook's distance diagnostics.
#[cfg(feature = "python")]
fn cooks_distance_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "cooks_d".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new(
        "cooks_distance".into(),
        DataType::Struct(fields),
    ))
}

/// Output type for per-row residual diagnostics (standardized / studentized /
/// externally studentized).
#[cfg(feature = "python")]
fn residual_diag_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "residuals".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new(
        "residual_diagnostics".into(),
        DataType::Struct(fields),
    ))
}

/// Output type for the residual outlier mask: boolean per row + count.
#[cfg(feature = "python")]
fn outlier_mask_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "is_outlier".into(),
            DataType::List(Box::new(DataType::Boolean)),
        ),
        Field::new("n_outliers".into(), DataType::UInt32),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("outliers".into(), DataType::Struct(fields)))
}

/// Output type for DFFITS diagnostics (one value per row).
#[cfg(feature = "python")]
fn dffits_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("dffits".into(), DataType::List(Box::new(DataType::Float64))),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("dffits_diag".into(), DataType::Struct(fields)))
}

/// Output type for influence mask diagnostics: is_influential per row + counts.
#[cfg(feature = "python")]
fn influence_mask_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "is_influential".into(),
            DataType::List(Box::new(DataType::Boolean)),
        ),
        Field::new("n_influential".into(), DataType::UInt32),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("influence".into(), DataType::Struct(fields)))
}

/// Output type for VIF mask diagnostics: per-feature boolean mask + counts.
#[cfg(feature = "python")]
fn vif_mask_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "is_high".into(),
            DataType::List(Box::new(DataType::Boolean)),
        ),
        Field::new("n_high".into(), DataType::UInt32),
        Field::new("n_features".into(), DataType::UInt32),
    ];
    Ok(Field::new("vif_mask".into(), DataType::Struct(fields)))
}

/// Output type for generalized VIF (GVIF) diagnostics: one value per group.
#[cfg(feature = "python")]
fn gvif_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("gvif".into(), DataType::List(Box::new(DataType::Float64))),
        Field::new("n_groups".into(), DataType::UInt32),
        Field::new("df".into(), DataType::List(Box::new(DataType::UInt32))),
        Field::new(
            "adjusted_gvif".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("gvif".into(), DataType::Struct(fields)))
}

/// Output type for Pearson chi-squared goodness-of-fit statistic.
#[cfg(feature = "python")]
fn chi_squared_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("chi_squared".into(), DataType::Float64),
        Field::new("df_resid".into(), DataType::UInt32),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("chi_squared".into(), DataType::Struct(fields)))
}

#[cfg(feature = "python")]
fn dispersion_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![Field::new("dispersion".into(), DataType::Float64)];
    Ok(Field::new("dispersion".into(), DataType::Struct(fields)))
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Build X matrix and y vector from input Series
fn build_xy_data(
    inputs: &[Series],
    y_idx: usize,
    x_start_idx: usize,
) -> PolarsResult<(Mat<f64>, Col<f64>)> {
    let y_series = super::inputs::as_f64(&inputs[y_idx])?;
    let n_rows = y_series.len();
    let n_features = inputs.len() - x_start_idx;

    // Build y vector
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    // Build X matrix (row-major order for faer). One cast per column, hoisted
    // out of the per-cell closure.
    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[x_start_idx + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    Ok((x, y))
}

/// Create linear regression output struct
#[allow(clippy::too_many_arguments)]
fn linear_output(
    intercept: Option<f64>,
    coefficients: &[f64],
    r_squared: f64,
    adj_r_squared: f64,
    mse: f64,
    rmse: f64,
    f_statistic: f64,
    f_pvalue: f64,
    aic: f64,
    bic: f64,
    n_obs: usize,
) -> PolarsResult<Series> {
    let intercept_s = Series::new("intercept".into(), &[intercept.unwrap_or(f64::NAN)]);
    // Create List series for coefficients
    let coef_inner = Series::new("item".into(), coefficients);
    let coef_s = Series::new("coefficients".into(), &[coef_inner]);
    let r2_s = Series::new("r_squared".into(), &[r_squared]);
    let adj_r2_s = Series::new("adj_r_squared".into(), &[adj_r_squared]);
    let mse_s = Series::new("mse".into(), &[mse]);
    let rmse_s = Series::new("rmse".into(), &[rmse]);
    let f_s = Series::new("f_statistic".into(), &[f_statistic]);
    let fp_s = Series::new("f_pvalue".into(), &[f_pvalue]);
    let aic_s = Series::new("aic".into(), &[aic]);
    let bic_s = Series::new("bic".into(), &[bic]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series(
        "regression".into(),
        1,
        [
            &intercept_s,
            &coef_s,
            &r2_s,
            &adj_r2_s,
            &mse_s,
            &rmse_s,
            &f_s,
            &fp_s,
            &aic_s,
            &bic_s,
            &n_s,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Create GLM output struct
fn glm_output(
    intercept: Option<f64>,
    coefficients: &[f64],
    aic: f64,
    bic: f64,
    n_obs: usize,
) -> PolarsResult<Series> {
    let intercept_s = Series::new("intercept".into(), &[intercept.unwrap_or(f64::NAN)]);
    // Create List series for coefficients
    let coef_inner = Series::new("item".into(), coefficients);
    let coef_s = Series::new("coefficients".into(), &[coef_inner]);
    let aic_s = Series::new("aic".into(), &[aic]);
    let bic_s = Series::new("bic".into(), &[bic]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series(
        "glm".into(),
        1,
        [&intercept_s, &coef_s, &aic_s, &bic_s, &n_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Create NaN output for linear models on error
fn linear_nan_output() -> PolarsResult<Series> {
    linear_output(
        None,
        &[],
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        0,
    )
}

/// Create NaN output for GLM models on error
fn glm_nan_output() -> PolarsResult<Series> {
    glm_output(None, &[], f64::NAN, f64::NAN, 0)
}

/// Create Quantile regression output struct
fn quantile_output(
    intercept: Option<f64>,
    coefficients: &[f64],
    tau: f64,
    pseudo_r_squared: f64,
    check_loss: f64,
    n_obs: usize,
) -> PolarsResult<Series> {
    let intercept_s = Series::new("intercept".into(), &[intercept.unwrap_or(f64::NAN)]);
    let coef_inner = Series::new("item".into(), coefficients);
    let coef_s = Series::new("coefficients".into(), &[coef_inner]);
    let tau_s = Series::new("tau".into(), &[tau]);
    let pseudo_r2_s = Series::new("pseudo_r_squared".into(), &[pseudo_r_squared]);
    let check_loss_s = Series::new("check_loss".into(), &[check_loss]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series(
        "quantile".into(),
        1,
        [
            &intercept_s,
            &coef_s,
            &tau_s,
            &pseudo_r2_s,
            &check_loss_s,
            &n_s,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Create NaN output for Quantile models on error
fn quantile_nan_output(tau: f64) -> PolarsResult<Series> {
    quantile_output(None, &[], tau, f64::NAN, f64::NAN, 0)
}

/// Create Isotonic regression output struct
fn isotonic_output(
    r_squared: f64,
    increasing: bool,
    fitted_values: &[f64],
    n_obs: usize,
) -> PolarsResult<Series> {
    let r2_s = Series::new("r_squared".into(), &[r_squared]);
    let inc_s = Series::new("increasing".into(), &[increasing]);
    let fitted_inner = Series::new("item".into(), fitted_values);
    let fitted_s = Series::new("fitted_values".into(), &[fitted_inner]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series(
        "isotonic".into(),
        1,
        [&r2_s, &inc_s, &fitted_s, &n_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Create NaN output for Isotonic models on error
fn isotonic_nan_output(increasing: bool) -> PolarsResult<Series> {
    isotonic_output(f64::NAN, increasing, &[], 0)
}

/// Extract coefficients as Vec<f64>
fn col_to_vec(col: &Col<f64>) -> Vec<f64> {
    (0..col.nrows()).map(|i| col[i]).collect()
}

/// Output type for coefficient summary (tidy format)
#[cfg(feature = "python")]
fn summary_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("term".into(), DataType::String),
        Field::new("estimate".into(), DataType::Float64),
        Field::new("std_error".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new(
        "summary".into(),
        DataType::List(Box::new(DataType::Struct(fields))),
    ))
}

/// Create coefficient summary output as List[Struct] (tidy format)
fn summary_output(
    terms: Vec<String>,
    estimates: Vec<f64>,
    std_errors: Vec<f64>,
    statistics: Vec<f64>,
    p_values: Vec<f64>,
) -> PolarsResult<Series> {
    let n = terms.len();

    // Build individual Series for struct fields
    let term_s = Series::new("term".into(), terms);
    let estimate_s = Series::new("estimate".into(), estimates);
    let std_error_s = Series::new("std_error".into(), std_errors);
    let statistic_s = Series::new("statistic".into(), statistics);
    let p_value_s = Series::new("p_value".into(), p_values);

    // Create struct from series
    let struct_ca = StructChunked::from_series(
        "item".into(),
        n,
        [&term_s, &estimate_s, &std_error_s, &statistic_s, &p_value_s].into_iter(),
    )?;

    // Wrap in a list (single element containing all coefficient rows)
    let struct_series = struct_ca.into_series();
    let list_s = Series::new("summary".into(), &[struct_series]);

    Ok(list_s)
}

/// Create empty summary output on error
fn summary_nan_output() -> PolarsResult<Series> {
    summary_output(vec![], vec![], vec![], vec![], vec![])
}

// ============================================================================
// Linear Regression Expressions
// ============================================================================

/// Default tolerance of the R-`lm`-style rank-deficiency (aliasing) test:
/// `anofox_regression::utils::LM_ALIAS_TOLERANCE` (= R `lm.fit`'s `tol`, `1e-7`).
fn default_alias_tolerance() -> f64 {
    LM_ALIAS_TOLERANCE
}

/// Named kwargs for the OLS/WLS fit/summary shims (additive — default matches
/// R `lm`'s rank-deficiency tolerance).
#[derive(Deserialize, Clone, Debug)]
pub struct LinearAliasKwargs {
    /// Relative tolerance of R `lm`'s rank-deficiency test: a column whose
    /// residual norm, after projecting out the intercept and the earlier
    /// kept columns, is below `alias_tolerance` times its own norm is
    /// aliased (NaN coefficient). Default [`LM_ALIAS_TOLERANCE`] = `1e-7`,
    /// as R's `lm`.
    #[serde(default = "default_alias_tolerance")]
    pub alias_tolerance: f64,
}

impl Default for LinearAliasKwargs {
    fn default() -> Self {
        Self {
            alias_tolerance: default_alias_tolerance(),
        }
    }
}

/// OLS fit callable from Rust callers (default R-`lm` aliasing tolerance).
///
/// Input contract: `[y, with_intercept (bool), solve_method (str|null), x_0, x_1, ...]`.
/// Returns a one-row struct Series matching [`linear_regression_output_dtype`].
pub fn ols_fit(inputs: &[Series]) -> PolarsResult<Series> {
    ols_fit_with(inputs, &LinearAliasKwargs::default())
}

/// Additive variant of [`ols_fit`] taking the named `alias_tolerance` option.
/// Same positional input contract.
pub fn ols_fit_with(inputs: &[Series], kwargs: &LinearAliasKwargs) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[2].str()?.get(0));

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let mut builder = OlsRegressor::builder()
        .with_intercept(with_intercept)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// OLS regression expression.
/// inputs[0] = y, inputs[1] = with_intercept (bool), inputs[2] = solve_method (string or null), inputs[3..] = x columns
/// kwargs: `alias_tolerance` (named, additive — see [`LinearAliasKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_ols(inputs: &[Series], kwargs: LinearAliasKwargs) -> PolarsResult<Series> {
    ols_fit_with(inputs, &kwargs)
}

/// Named kwargs of the ridge / elastic-net fit and summary shims (all
/// optional; `None` keeps the anofox-regression builder default).
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct PenaltyKwargs {
    /// `"raw"` (default) or `"glmnet"` (anofox-regression `LambdaScaling`).
    pub lambda_scaling: Option<String>,
    /// Elastic net only: maximum coordinate-descent iterations.
    pub max_iter: Option<usize>,
    /// Elastic net only: coordinate-descent convergence tolerance.
    pub tol: Option<f64>,
}

/// Named kwargs of the ridge / elastic-net / quantile / lm_dynamic predict
/// shims: the output `prefix` plus optional model options.
#[derive(Deserialize, Clone, Debug)]
pub struct PredictOptionsKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// Ridge / elastic net: `"raw"` or `"glmnet"`.
    #[serde(default)]
    pub lambda_scaling: Option<String>,
    /// Elastic net: maximum coordinate-descent iterations.
    #[serde(default)]
    pub max_iter: Option<usize>,
    /// Elastic net: convergence tolerance.
    #[serde(default)]
    pub tol: Option<f64>,
    /// Quantile: L1 penalty on the slopes (default 0).
    #[serde(default)]
    pub alpha: Option<f64>,
    /// lm_dynamic: `"confidence"` / `"prediction"` intervals (`None`: NaN);
    /// quantile: `"confidence"` only.
    #[serde(default)]
    pub interval: Option<String>,
    /// lm_dynamic / quantile: interval level (default 0.95).
    #[serde(default)]
    pub level: Option<f64>,
    /// Quantile: standard-error type of the confidence interval
    /// (`"nid"` default, `"iid"`, `"boot"`).
    #[serde(default)]
    pub se: Option<String>,
    /// Quantile: bootstrap replications for `se = "boot"` (default 200).
    #[serde(default)]
    pub n_boot: Option<usize>,
    /// Quantile: bootstrap seed for `se = "boot"` (default 0).
    #[serde(default)]
    pub seed: Option<u64>,
}

impl PredictOptionsKwargs {
    fn with_prefix(prefix: String) -> Self {
        Self {
            prefix,
            lambda_scaling: None,
            max_iter: None,
            tol: None,
            alpha: None,
            interval: None,
            level: None,
            se: None,
            n_boot: None,
            seed: None,
        }
    }
}

#[cfg(feature = "python")]
fn predict_options_output_dtype(
    input_fields: &[Field],
    kwargs: PredictOptionsKwargs,
) -> PolarsResult<Field> {
    predict_output_dtype_with_prefix(
        input_fields,
        PredictKwargs {
            prefix: kwargs.prefix,
        },
    )
}

/// Parse a `lambda_scaling` kwarg (`None` = `"raw"`).
fn parse_lambda_scaling(s: Option<&str>) -> PolarsResult<LambdaScaling> {
    match s.map(str::to_ascii_lowercase).as_deref() {
        None | Some("raw") => Ok(LambdaScaling::Raw),
        Some("glmnet") => Ok(LambdaScaling::Glmnet),
        Some(other) => Err(polars_err!(
            ComputeError: "unknown lambda_scaling '{}' (expected 'raw' or 'glmnet')",
            other
        )),
    }
}

/// Elastic-net builder with the [`PenaltyKwargs`] options applied.
fn elastic_net_builder(
    lambda: f64,
    alpha: f64,
    with_intercept: bool,
    lambda_scaling: Option<&str>,
    max_iter: Option<usize>,
    tol: Option<f64>,
) -> PolarsResult<ElasticNetRegressor> {
    let mut b = ElasticNetRegressor::builder()
        .lambda(lambda)
        .alpha(alpha)
        .with_intercept(with_intercept)
        .lambda_scaling(parse_lambda_scaling(lambda_scaling)?);
    if let Some(m) = max_iter {
        b = b.max_iterations(m);
    }
    if let Some(t) = tol {
        b = b.tolerance(t);
    }
    Ok(b.build())
}

/// Ridge fit callable from Rust callers.
///
/// Input contract: `[y, lambda (f64), with_intercept (bool), solve_method (str|null), x_0, ...]`.
pub fn ridge_fit(inputs: &[Series]) -> PolarsResult<Series> {
    ridge_fit_with(inputs, &PenaltyKwargs::default())
}

/// Additive variant of [`ridge_fit`] taking the named [`PenaltyKwargs`]
/// (`lambda_scaling`). Same positional input contract.
pub fn ridge_fit_with(inputs: &[Series], kwargs: &PenaltyKwargs) -> PolarsResult<Series> {
    let scaling = parse_lambda_scaling(kwargs.lambda_scaling.as_deref())?;
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[3].str()?.get(0));

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let mut builder = RidgeRegressor::builder()
        .lambda(lambda)
        .with_intercept(with_intercept)
        .lambda_scaling(scaling);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// Ridge regression expression.
/// inputs[0] = y, inputs[1] = lambda, inputs[2] = with_intercept, inputs[3] = solve_method (string or null), inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_ridge(inputs: &[Series], kwargs: PenaltyKwargs) -> PolarsResult<Series> {
    ridge_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_elastic_net` expression shim.
pub fn elastic_net_fit(inputs: &[Series]) -> PolarsResult<Series> {
    elastic_net_fit_with(inputs, &PenaltyKwargs::default())
}

/// Additive variant of [`elastic_net_fit`] taking the named [`PenaltyKwargs`]
/// (`lambda_scaling`, `max_iter`, `tol`). Same positional input contract.
pub fn elastic_net_fit_with(inputs: &[Series], kwargs: &PenaltyKwargs) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.0);
    let alpha = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);

    let model = elastic_net_builder(
        lambda,
        alpha,
        with_intercept,
        kwargs.lambda_scaling.as_deref(),
        kwargs.max_iter,
        kwargs.tol,
    )?;
    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// Elastic Net regression expression.
/// inputs[0] = y, inputs[1] = lambda, inputs[2] = alpha (L1 ratio), inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_elastic_net(inputs: &[Series], kwargs: PenaltyKwargs) -> PolarsResult<Series> {
    elastic_net_fit_with(inputs, &kwargs)
}

/// WLS fit callable from Rust callers (default R-`lm` aliasing tolerance).
///
/// Input contract: `[y, weights (f64), with_intercept (bool), solve_method (str|null), x_0, ...]`.
pub fn wls_fit(inputs: &[Series]) -> PolarsResult<Series> {
    wls_fit_with(inputs, &LinearAliasKwargs::default())
}

/// Additive variant of [`wls_fit`] taking the named `alias_tolerance` option.
/// Same positional input contract.
pub fn wls_fit_with(inputs: &[Series], kwargs: &LinearAliasKwargs) -> PolarsResult<Series> {
    let weights_series = super::inputs::as_f64(&inputs[1])?;
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[3].str()?.get(0));

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let weights_vec: Vec<f64> = weights_series.into_no_null_iter().collect();
    let weights = Col::from_fn(weights_vec.len(), |i| weights_vec[i]);

    let mut builder = WlsRegressor::builder()
        .with_intercept(with_intercept)
        .weights(weights)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// WLS regression expression.
/// inputs[0] = y, inputs[1] = weights, inputs[2] = with_intercept, inputs[3] = solve_method (string or null), inputs[4..] = x columns
/// kwargs: `alias_tolerance` (named, additive — see [`LinearAliasKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_wls(inputs: &[Series], kwargs: LinearAliasKwargs) -> PolarsResult<Series> {
    wls_fit_with(inputs, &kwargs)
}

/// Default diagonal of the initial RLS P matrix (P0 = delta*I), matching
/// `anofox_regression::solvers::RlsRegressorBuilder`'s own default.
fn default_initial_p_diagonal() -> f64 {
    1e6
}

/// Named kwargs for the RLS fit/summary shims (additive — default matches the
/// pre-existing RlsRegressorBuilder default of 1e6).
#[derive(Deserialize, Clone, Debug)]
pub struct RlsKwargs {
    /// Diagonal of the initial covariance P0 = delta*I. Default 1e6 (vague
    /// prior); smaller values shrink early estimates toward zero.
    #[serde(default = "default_initial_p_diagonal")]
    pub initial_p_diagonal: f64,
}

impl Default for RlsKwargs {
    fn default() -> Self {
        Self {
            initial_p_diagonal: default_initial_p_diagonal(),
        }
    }
}

/// Named kwargs for the RLS predict shim: output-column `prefix` plus the
/// `initial_p_diagonal` option.
#[derive(Deserialize, Clone, Debug)]
pub struct RlsPredictKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// See [`RlsKwargs::initial_p_diagonal`].
    #[serde(default = "default_initial_p_diagonal")]
    pub initial_p_diagonal: f64,
}

/// Public Rust-callable variant. Same input contract as the `pl_rls` expression shim.
pub fn rls_fit(inputs: &[Series]) -> PolarsResult<Series> {
    rls_fit_with(inputs, &RlsKwargs::default())
}

/// Additive variant of [`rls_fit`] taking the named `initial_p_diagonal`
/// option. Same positional input contract.
pub fn rls_fit_with(inputs: &[Series], kwargs: &RlsKwargs) -> PolarsResult<Series> {
    let forgetting_factor = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.99);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let model = RlsRegressor::builder()
        .forgetting_factor(forgetting_factor)
        .with_intercept(with_intercept)
        .initial_p_diagonal(kwargs.initial_p_diagonal)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// RLS regression expression.
/// inputs[0] = y, inputs[1] = forgetting_factor, inputs[2] = with_intercept, inputs[3..] = x columns
/// kwargs: `initial_p_diagonal` (named, additive — see [`RlsKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_rls(inputs: &[Series], kwargs: RlsKwargs) -> PolarsResult<Series> {
    rls_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_bls` expression shim.
pub fn bls_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lower_bound = super::inputs::as_f64(&inputs[1])?.get(0);
    let upper_bound = super::inputs::as_f64(&inputs[2])?.get(0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let mut builder = BlsRegressor::builder().with_intercept(with_intercept);

    if let Some(lb) = lower_bound {
        builder = builder.lower_bound_all(lb);
    }
    if let Some(ub) = upper_bound {
        builder = builder.upper_bound_all(ub);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// BLS (Bounded Least Squares) regression expression.
/// inputs[0] = y, inputs[1] = lower_bound, inputs[2] = upper_bound, inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_bls(inputs: &[Series]) -> PolarsResult<Series> {
    bls_fit(inputs)
}

/// Huber fit callable from Rust callers.
///
/// Input contract: `[y, epsilon (f64), alpha (f64), with_intercept (bool), max_iter (u32), tol (f64), x_0, ...]`.
pub fn huber_fit(inputs: &[Series]) -> PolarsResult<Series> {
    huber_fit_with(inputs, &HuberKwargs::default())
}

/// Named kwargs of the `pl_huber` shim.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct HuberKwargs {
    /// Scale estimator: `"mad"` (IRLS at the MAD scale, `MASS::rlm`; default)
    /// or `"joint"` (scikit-learn's joint coefficient / scale estimator).
    pub scale: String,
}

impl Default for HuberKwargs {
    fn default() -> Self {
        Self {
            scale: "mad".to_string(),
        }
    }
}

/// Additive variant of [`huber_fit`] taking the named `scale` option. Same
/// positional input contract.
pub fn huber_fit_with(inputs: &[Series], kwargs: &HuberKwargs) -> PolarsResult<Series> {
    let scale_method = match kwargs.scale.to_ascii_lowercase().as_str() {
        "mad" => HuberScale::Mad,
        "joint" => HuberScale::Joint,
        other => {
            return Err(polars_err!(
                ComputeError: "huber: unknown scale '{}' (expected 'mad' or 'joint')",
                other
            ))
        }
    };
    let epsilon = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.35);
    let alpha = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0001);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);
    let max_iter = super::inputs::as_u32(&inputs[4])?.get(0).unwrap_or(100) as usize;
    let tol = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(1e-5);

    let (x, y) = match build_xy_data(inputs, 0, 6) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let model = HuberRegressor::builder()
        .epsilon(epsilon)
        .alpha(alpha)
        .with_intercept(with_intercept)
        .max_iterations(max_iter)
        .tolerance(tol)
        .scale_method(scale_method)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// Huber M-estimator robust regression expression.
/// inputs[0] = y, inputs[1] = epsilon, inputs[2] = alpha, inputs[3] = with_intercept,
/// inputs[4] = max_iter (u32), inputs[5] = tol, inputs[6..] = x columns
/// kwargs: `scale` (see [`HuberKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_huber(inputs: &[Series], kwargs: HuberKwargs) -> PolarsResult<Series> {
    huber_fit_with(inputs, &kwargs)
}

/// Sklearn-style LogisticRegression fit callable from Rust callers.
///
/// Input contract: `[y, c (f64), penalty (str: "none" | "l2"), threshold (f64),
///                   with_intercept (bool), max_iter (u32), tol (f64), x_0, ...]`.
pub fn logistic_regression_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let out = logistic_regression_fit_with(inputs, &LogisticRegressionKwargs::default())?;
    // The original five-field GLM struct.
    let ca = out.struct_()?;
    let fields: Vec<Series> = ca.fields_as_series().into_iter().take(5).collect();
    StructChunked::from_series("glm".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Named kwargs of the `pl_logistic_regression` shim (additive; defaults keep
/// the inference fields NaN / empty).
#[derive(Deserialize, Clone, Debug)]
pub struct LogisticRegressionKwargs {
    /// Compute Wald standard errors, z values, p-values and intervals.
    #[serde(default)]
    pub compute_inference: bool,
    /// Level of the Wald intervals.
    #[serde(default = "default_confidence_level")]
    pub confidence_level: f64,
}

impl Default for LogisticRegressionKwargs {
    fn default() -> Self {
        Self {
            compute_inference: false,
            confidence_level: 0.95,
        }
    }
}

fn default_confidence_level() -> f64 {
    0.95
}

/// Output type of `pl_logistic_regression`: the GLM struct plus trailing
/// Wald inference fields (slopes as lists, the intercept as scalars).
#[cfg(feature = "python")]
fn logistic_regression_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let base = glm_output_dtype(input_fields)?;
    let DataType::Struct(mut fields) = base.dtype().clone() else {
        unreachable!("glm_output_dtype is a struct")
    };
    let list = || DataType::List(Box::new(DataType::Float64));
    fields.extend([
        Field::new("std_errors".into(), list()),
        Field::new("z_values".into(), list()),
        Field::new("p_values".into(), list()),
        Field::new("conf_interval_lower".into(), list()),
        Field::new("conf_interval_upper".into(), list()),
        Field::new("intercept_std_error".into(), DataType::Float64),
        Field::new("intercept_p_value".into(), DataType::Float64),
    ]);
    Ok(Field::new("glm".into(), DataType::Struct(fields)))
}

/// [`logistic_regression_fit`] with the named `compute_inference` /
/// `confidence_level` options; returns the GLM struct plus trailing
/// `std_errors`, `z_values`, `p_values`, `conf_interval_lower`,
/// `conf_interval_upper` (slopes) and `intercept_std_error`,
/// `intercept_p_value` (NaN / empty without inference). Same positional
/// input contract.
pub fn logistic_regression_fit_with(
    inputs: &[Series],
    kwargs: &LogisticRegressionKwargs,
) -> PolarsResult<Series> {
    let c = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.0);
    let penalty = inputs[2].str()?.get(0).unwrap_or("l2");
    let threshold = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[4].bool()?.get(0).unwrap_or(true);
    let max_iter = super::inputs::as_u32(&inputs[5])?.get(0).unwrap_or(100) as usize;
    let tol = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(1e-6);

    let nan_out = || logistic_regression_output(glm_nan_output()?, None);
    let (x, y) = match build_xy_data(inputs, 0, 7) {
        Ok(data) => data,
        Err(_) => return nan_out(),
    };

    let penalty_enum = match penalty {
        "none" | "None" => Penalty::None,
        _ => Penalty::L2(1.0 / c),
    };

    let level = kwargs.confidence_level;
    let model = LogisticRegressor::builder()
        .penalty(penalty_enum)
        .threshold(threshold)
        .with_intercept(with_intercept)
        .max_iterations(max_iter)
        .tolerance(tol)
        .compute_inference(kwargs.compute_inference)
        .confidence_level(if level > 0.0 && level < 1.0 {
            level
        } else {
            0.95
        })
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let inner = fitted.inner();
            let result = inner.result();
            let base = glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )?;
            logistic_regression_output(base, kwargs.compute_inference.then_some(result))
        }
        Err(_) => nan_out(),
    }
}

/// Append the Wald inference fields of `result` (or NaN / empty) to the GLM
/// struct `base`.
fn logistic_regression_output(
    base: Series,
    result: Option<&anofox_regression::core::RegressionResult>,
) -> PolarsResult<Series> {
    let list = |name: &str, v: Option<&faer::Col<f64>>| {
        let inner = Series::new("item".into(), v.map(col_to_vec).unwrap_or_default());
        Series::new(name.into(), &[inner])
    };
    let scalar = |name: &str, v: Option<f64>| Series::new(name.into(), &[v.unwrap_or(f64::NAN)]);
    let mut fields: Vec<Series> = base.struct_()?.fields_as_series();
    fields.extend([
        list("std_errors", result.and_then(|r| r.std_errors.as_ref())),
        list("z_values", result.and_then(|r| r.t_statistics.as_ref())),
        list("p_values", result.and_then(|r| r.p_values.as_ref())),
        list(
            "conf_interval_lower",
            result.and_then(|r| r.conf_interval_lower.as_ref()),
        ),
        list(
            "conf_interval_upper",
            result.and_then(|r| r.conf_interval_upper.as_ref()),
        ),
        scalar(
            "intercept_std_error",
            result.and_then(|r| r.intercept_std_error),
        ),
        scalar(
            "intercept_p_value",
            result.and_then(|r| r.intercept_p_value),
        ),
    ]);
    StructChunked::from_series("glm".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Sklearn-style logistic regression expression.
/// inputs[0] = y, inputs[1] = C, inputs[2] = penalty ("none"|"l2"),
/// inputs[3] = threshold, inputs[4] = with_intercept, inputs[5] = max_iter (u32),
/// inputs[6] = tol, inputs[7..] = x columns
/// kwargs: `compute_inference`, `confidence_level` (see [`LogisticRegressionKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=logistic_regression_output_dtype)]
fn pl_logistic_regression(
    inputs: &[Series],
    kwargs: LogisticRegressionKwargs,
) -> PolarsResult<Series> {
    logistic_regression_fit_with(inputs, &kwargs)
}

/// PLS regression fit callable from Rust callers.
///
/// Input contract: `[y, n_components (u32), with_intercept (bool), tol (f64),
///                   scale (bool), x_0, ...]`.
pub fn pls_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let n_components = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let tol = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(1e-6);
    let scale = inputs[4].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 5) {
        Ok(data) => data,
        Err(_) => return linear_nan_output(),
    };

    let model = PlsRegressor::builder()
        .n_components(n_components)
        .with_intercept(with_intercept)
        .tolerance(tol)
        .scale(scale)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            linear_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.f_statistic,
                result.f_pvalue,
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => linear_nan_output(),
    }
}

/// Partial Least Squares regression expression.
/// inputs[0] = y, inputs[1] = n_components (u32), inputs[2] = with_intercept,
/// inputs[3] = tol, inputs[4] = scale (bool), inputs[5..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=linear_regression_output_dtype)]
fn pl_pls(inputs: &[Series]) -> PolarsResult<Series> {
    pls_fit(inputs)
}

// ============================================================================
// Robust Regression Expressions
// ============================================================================

/// Quantile fit callable from Rust callers.
///
/// Input contract: `[y, tau (f64), with_intercept (bool), x_0, ...]`.
pub fn quantile_fit(inputs: &[Series]) -> PolarsResult<Series> {
    quantile_fit_with(inputs, &QuantileKwargs::default())
}

/// Named kwargs of the `pl_quantile` shim.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct QuantileKwargs {
    /// L1 penalty on the slopes (default 0: unpenalized `quantreg::rq`),
    /// scikit-learn's `QuantileRegressor(alpha)` objective.
    pub alpha: f64,
}

fn check_quantile_alpha(alpha: f64) -> PolarsResult<()> {
    if alpha.is_finite() && alpha >= 0.0 {
        Ok(())
    } else {
        Err(polars_err!(
            ComputeError: "quantile: alpha must be finite and >= 0, got {}",
            alpha
        ))
    }
}

/// Additive variant of [`quantile_fit`] taking the named `alpha` option. Same
/// positional input contract.
pub fn quantile_fit_with(inputs: &[Series], kwargs: &QuantileKwargs) -> PolarsResult<Series> {
    check_quantile_alpha(kwargs.alpha)?;
    let tau = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return quantile_nan_output(tau),
    };

    let model = QuantileRegressor::builder()
        .tau(tau)
        .with_intercept(with_intercept)
        .alpha(kwargs.alpha)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            quantile_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                fitted.tau(),
                fitted.pseudo_r_squared(),
                fitted.check_loss(),
                result.n_observations,
            )
        }
        Err(_) => quantile_nan_output(tau),
    }
}

/// Quantile regression expression.
/// inputs[0] = y, inputs[1] = tau, inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=quantile_output_dtype)]
fn pl_quantile(inputs: &[Series], kwargs: QuantileKwargs) -> PolarsResult<Series> {
    quantile_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_isotonic` expression shim.
pub fn isotonic_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let increasing = inputs[2].bool()?.get(0).unwrap_or(true);

    // Extract y values
    let y_series = super::inputs::as_f64(&inputs[0])?;
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    // Extract x values (single column)
    let x_series = super::inputs::as_f64(&inputs[1])?;
    let x_vec: Vec<f64> = x_series.into_no_null_iter().collect();
    let x = Col::from_fn(x_vec.len(), |i| x_vec[i]);

    if x.nrows() != y.nrows() || x.nrows() < 2 {
        return isotonic_nan_output(increasing);
    }

    let model = IsotonicRegressor::builder().increasing(increasing).build();

    match model.fit_1d(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            isotonic_output(
                result.r_squared,
                fitted.is_increasing(),
                &col_to_vec(fitted.fitted_values()),
                result.n_observations,
            )
        }
        Err(_) => isotonic_nan_output(increasing),
    }
}

/// Isotonic regression expression.
/// inputs[0] = y, inputs[1] = x (single feature), inputs[2] = increasing
#[cfg(feature = "python")]
#[polars_expr(output_type_func=isotonic_output_dtype)]
fn pl_isotonic(inputs: &[Series]) -> PolarsResult<Series> {
    isotonic_fit(inputs)
}

/// Quantile summary fit — tidy coefficient table.
///
/// Input contract: `[y, tau (f64), with_intercept (bool), x_0, ...]`.
/// Without a standard-error type the `std_error`, `statistic`, and `p_value`
/// columns are NaN; [`quantile_summary_fit_se`] fills them
/// (`quantreg::summary.rq`).
pub fn quantile_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    quantile_summary_fit_with(inputs, &QuantileKwargs::default())
}

/// Additive variant of [`quantile_summary_fit`] taking the named `alpha`
/// (L1 penalty) option of [`QuantileKwargs`]. Same positional input contract.
pub fn quantile_summary_fit_with(
    inputs: &[Series],
    kwargs: &QuantileKwargs,
) -> PolarsResult<Series> {
    quantile_summary_fit_se(
        inputs,
        &QuantileSummaryKwargs {
            alpha: kwargs.alpha,
            ..Default::default()
        },
    )
}

/// Named kwargs of the `pl_quantile_summary` shim: [`QuantileKwargs`] plus
/// the standard-error type of `quantreg::summary.rq`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct QuantileSummaryKwargs {
    /// L1 penalty on the slopes (default 0). Inference needs `alpha == 0`.
    pub alpha: f64,
    /// `None` (default: NaN inference columns), `"iid"`, `"nid"` or `"boot"`.
    pub se: Option<String>,
    /// Bootstrap replications for `se = "boot"` (default 200).
    pub n_boot: Option<usize>,
    /// Seed of the bootstrap resampling for `se = "boot"` (default 0).
    pub seed: Option<u64>,
}

/// Parse a quantile standard-error type (`"iid"`, `"nid"`, `"boot"`).
pub(crate) fn parse_quantile_se(
    se: &str,
    n_boot: Option<usize>,
    seed: Option<u64>,
) -> Result<QuantileSe, String> {
    match se.to_ascii_lowercase().as_str() {
        "iid" => Ok(QuantileSe::Iid),
        "nid" => Ok(QuantileSe::Nid),
        "boot" => {
            let r = n_boot.unwrap_or(200);
            if r < 2 {
                return Err(format!("n_boot must be >= 2, got {r}"));
            }
            Ok(QuantileSe::Boot {
                seed: seed.unwrap_or(0),
                r,
            })
        }
        other => Err(format!(
            "unknown quantile se '{other}' (expected 'iid', 'nid' or 'boot')"
        )),
    }
}

fn quantile_se_kwarg(
    se: Option<&str>,
    n_boot: Option<usize>,
    seed: Option<u64>,
    alpha: f64,
) -> PolarsResult<Option<QuantileSe>> {
    let Some(se) = se else { return Ok(None) };
    let parsed =
        parse_quantile_se(se, n_boot, seed).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    if alpha > 0.0 {
        return Err(polars_err!(
            ComputeError: "quantile: se requires an unpenalized fit (alpha = 0), got alpha = {}",
            alpha
        ));
    }
    Ok(Some(parsed))
}

/// Variant of [`quantile_summary_fit`] taking [`QuantileSummaryKwargs`]: with
/// `se` set the `std_error`, `statistic` (`estimate / std_error`) and
/// two-sided `p_value` (Student's t, `n - k` d.f.) columns follow
/// `quantreg::summary.rq(se = ...)` (anofox-regression
/// `FittedQuantile::inference`). Same positional input contract.
pub fn quantile_summary_fit_se(
    inputs: &[Series],
    kwargs: &QuantileSummaryKwargs,
) -> PolarsResult<Series> {
    check_quantile_alpha(kwargs.alpha)?;
    let se = quantile_se_kwarg(
        kwargs.se.as_deref(),
        kwargs.n_boot,
        kwargs.seed,
        kwargs.alpha,
    )?;
    let tau = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let model = QuantileRegressor::builder()
        .tau(tau)
        .with_intercept(with_intercept)
        .alpha(kwargs.alpha)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let terms = build_term_names(n_features, with_intercept);
            let mut estimates = Vec::new();
            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
            }
            estimates.extend(col_to_vec(fitted.coefficients()));
            let nans = vec![f64::NAN; estimates.len()];
            match se.map(|se| fitted.inference(&x, &y, se, 0.95)) {
                Some(Ok(inf)) => {
                    summary_output(terms, estimates, inf.std_error, inf.statistic, inf.p_value)
                }
                _ => summary_output(terms, estimates, nans.clone(), nans.clone(), nans),
            }
        }
        Err(_) => summary_nan_output(),
    }
}

/// Quantile summary expression.
/// inputs[0] = y, inputs[1] = tau, inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_quantile_summary(inputs: &[Series], kwargs: QuantileSummaryKwargs) -> PolarsResult<Series> {
    quantile_summary_fit_se(inputs, &kwargs)
}

/// Named kwargs of the `pl_quantile_process` shim.
#[derive(Deserialize, Clone, Debug)]
pub struct QuantileProcessKwargs {
    /// Quantiles `τ` to fit (each in (0, 1)).
    pub taus: Vec<f64>,
    /// `None` (point estimates only), `"iid"`, `"nid"` or `"boot"`.
    #[serde(default)]
    pub se: Option<String>,
    /// Confidence level of `conf_low` / `conf_high` (default 0.95).
    #[serde(default)]
    pub level: Option<f64>,
    /// Bootstrap replications for `se = "boot"` (default 200).
    #[serde(default)]
    pub n_boot: Option<usize>,
    /// Bootstrap seed for `se = "boot"` (default 0).
    #[serde(default)]
    pub seed: Option<u64>,
}

#[cfg(feature = "python")]
fn quantile_process_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("tau".into(), DataType::Float64),
        Field::new("term".into(), DataType::String),
        Field::new("estimate".into(), DataType::Float64),
        Field::new("std_error".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("conf_low".into(), DataType::Float64),
        Field::new("conf_high".into(), DataType::Float64),
    ];
    Ok(Field::new(
        "quantile_process".into(),
        DataType::List(Box::new(DataType::Struct(fields))),
    ))
}

fn quantile_process_output(rows: &[QuantileInference], n_features: usize) -> PolarsResult<Series> {
    let mut tau = Vec::new();
    let mut term = Vec::new();
    let mut cols: [Vec<f64>; 6] = Default::default();
    for r in rows {
        let names = build_term_names(n_features, r.has_intercept);
        for (j, name) in names.into_iter().enumerate() {
            tau.push(r.tau);
            term.push(name);
            cols[0].push(r.estimate[j]);
            cols[1].push(r.std_error[j]);
            cols[2].push(r.statistic[j]);
            cols[3].push(r.p_value[j]);
            cols[4].push(r.conf_low[j]);
            cols[5].push(r.conf_high[j]);
        }
    }
    let n = tau.len();
    let names = [
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ];
    let mut series = vec![
        Series::new("tau".into(), tau),
        Series::new("term".into(), term),
    ];
    for (name, v) in names.iter().zip(cols) {
        series.push(Series::new((*name).into(), v));
    }
    let st = StructChunked::from_series("item".into(), n, series.iter())?;
    Ok(Series::new("quantile_process".into(), &[st.into_series()]))
}

/// Regression-quantile process (anofox-regression
/// `quantile_inference::quantile_process`): one quantile regression per `τ`
/// in `kwargs.taus`, as `quantreg::rq(y ~ x, tau = taus)`, with
/// `summary.rq(se = ...)` standard errors and `t`-based confidence limits
/// when `se` is set (NaN otherwise). One row per `(tau, term)`.
///
/// Input contract: `[y, with_intercept (bool), x_0, ...]`. A group that cannot
/// be fitted gives an empty list.
pub fn quantile_process_fit(
    inputs: &[Series],
    kwargs: &QuantileProcessKwargs,
) -> PolarsResult<Series> {
    let se = quantile_se_kwarg(kwargs.se.as_deref(), kwargs.n_boot, kwargs.seed, 0.0)?;
    let level = kwargs.level.unwrap_or(0.95);
    if !(level > 0.0 && level < 1.0) {
        return Err(polars_err!(
            ComputeError: "quantile_process: level must be in (0, 1), got {}",
            level
        ));
    }
    if kwargs.taus.is_empty() || kwargs.taus.iter().any(|t| !(*t > 0.0 && *t < 1.0)) {
        return Err(polars_err!(
            ComputeError: "quantile_process: taus must be non-empty and each in (0, 1), got {:?}",
            kwargs.taus
        ));
    }
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 2;
    let rows = build_xy_data(inputs, 0, 2)
        .ok()
        .and_then(|(x, y)| quantile_process(&x, &y, &kwargs.taus, with_intercept, se, level).ok())
        .unwrap_or_default();
    quantile_process_output(&rows, n_features)
}

/// Quantile process expression.
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=quantile_process_output_dtype)]
fn pl_quantile_process(inputs: &[Series], kwargs: QuantileProcessKwargs) -> PolarsResult<Series> {
    quantile_process_fit(inputs, &kwargs)
}

// ============================================================================
// Diagnostics Expressions
// ============================================================================

/// Condition number diagnostic output helper.
fn condition_output(
    condition_number: f64,
    condition_number_xtx: f64,
    singular_values: &[f64],
    condition_indices: &[f64],
    severity: &str,
    warning: Option<&str>,
) -> PolarsResult<Series> {
    let cond_s = Series::new("condition_number".into(), &[condition_number]);
    let cond_xtx_s = Series::new("condition_number_xtx".into(), &[condition_number_xtx]);
    let sv_inner = Series::new("item".into(), singular_values);
    let sv_s = Series::new("singular_values".into(), &[sv_inner]);
    let ci_inner = Series::new("item".into(), condition_indices);
    let ci_s = Series::new("condition_indices".into(), &[ci_inner]);
    let severity_s = Series::new("severity".into(), &[severity]);
    let warning_s = Series::new("warning".into(), &[warning.unwrap_or("")]);

    StructChunked::from_series(
        "condition".into(),
        1,
        [&cond_s, &cond_xtx_s, &sv_s, &ci_s, &severity_s, &warning_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// NaN output for condition number diagnostics on error.
fn condition_nan_output() -> PolarsResult<Series> {
    condition_output(f64::NAN, f64::NAN, &[], &[], "Unknown", None)
}

/// Public Rust-callable variant. Same input contract as the `pl_condition_number` expression shim.
pub fn condition_number_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let with_intercept = inputs[0].bool()?.get(0).unwrap_or(true);

    let n_cols = inputs.len() - 1;
    if n_cols == 0 {
        return condition_nan_output();
    }

    let n_rows = inputs[1].len();
    if n_rows < 2 {
        return condition_nan_output();
    }

    // Build X matrix. One cast per column, hoisted out of the per-cell closure.
    let x_cols: Vec<Float64Chunked> = (0..n_cols)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_cols, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    // Check for NaN values
    for i in 0..n_rows {
        for j in 0..n_cols {
            if x[(i, j)].is_nan() {
                return condition_nan_output();
            }
        }
    }

    let diag = condition_diagnostic(&x, with_intercept);

    let severity_str = match diag.severity {
        ConditionSeverity::WellConditioned => "WellConditioned",
        ConditionSeverity::Moderate => "Moderate",
        ConditionSeverity::High => "High",
        ConditionSeverity::Severe => "Severe",
        _ => "Unknown",
    };

    condition_output(
        diag.condition_number,
        diag.condition_number_xtx,
        &diag.singular_values,
        &diag.condition_indices,
        severity_str,
        diag.warning.as_deref(),
    )
}

/// Condition number diagnostics expression.
/// inputs[0] = with_intercept, inputs[1..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=condition_number_output_dtype)]
fn pl_condition_number(inputs: &[Series]) -> PolarsResult<Series> {
    condition_number_fit(inputs)
}

/// Convert SeparationType to string.
fn separation_type_to_string(sep_type: &SeparationType) -> &'static str {
    match sep_type {
        SeparationType::None => "None",
        SeparationType::Complete => "Complete",
        SeparationType::Quasi => "Quasi",
        SeparationType::MonotonicResponse => "MonotonicResponse",
        _ => "Unknown",
    }
}

/// Separation check output helper.
fn separation_output(check: &SeparationCheck) -> PolarsResult<Series> {
    let has_separation_s = Series::new("has_separation".into(), &[check.has_separation]);
    let predictors_u32: Vec<u32> = check
        .separated_predictors
        .iter()
        .map(|&p| p as u32)
        .collect();
    let predictors_inner = Series::new("item".into(), &predictors_u32);
    let predictors_s = Series::new("separated_predictors".into(), &[predictors_inner]);
    let types_strs: Vec<&str> = check
        .separation_types
        .iter()
        .map(separation_type_to_string)
        .collect();
    let types_inner = Series::new("item".into(), &types_strs);
    let types_s = Series::new("separation_types".into(), &[types_inner]);
    let warning_s = Series::new(
        "warning".into(),
        &[check.warning_message.as_deref().unwrap_or("")],
    );

    StructChunked::from_series(
        "separation".into(),
        1,
        [&has_separation_s, &predictors_s, &types_s, &warning_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Empty/default output for separation check.
fn separation_default_output() -> PolarsResult<Series> {
    separation_output(&SeparationCheck::default())
}

/// Public Rust-callable variant. Same input contract as the `pl_check_binary_separation` expression shim.
pub fn check_binary_separation_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.is_empty() {
        return separation_default_output();
    }

    let y_series = super::inputs::as_f64(&inputs[0])?;
    let n_rows = y_series.len();
    let n_cols = inputs.len() - 1;

    if n_cols == 0 || n_rows < 2 {
        return separation_default_output();
    }

    // Build y vector
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    // Build X matrix
    let x_cols: Vec<Float64Chunked> = (0..n_cols)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_cols, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    // Check for NaN values
    for i in 0..n_rows {
        for j in 0..n_cols {
            if x[(i, j)].is_nan() {
                return separation_default_output();
            }
        }
    }
    for i in 0..y_vec.len() {
        if y[i].is_nan() {
            return separation_default_output();
        }
    }

    let check = check_binary_separation(&x, &y);
    separation_output(&check)
}

/// Check binary response (logistic/probit) data for quasi-separation.
/// inputs[0] = y (binary), inputs[1..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=separation_check_output_dtype)]
fn pl_check_binary_separation(inputs: &[Series]) -> PolarsResult<Series> {
    check_binary_separation_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_check_count_sparsity` expression shim.
pub fn check_count_sparsity_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.is_empty() {
        return separation_default_output();
    }

    let y_series = super::inputs::as_f64(&inputs[0])?;
    let n_rows = y_series.len();
    let n_cols = inputs.len() - 1;

    if n_cols == 0 || n_rows < 2 {
        return separation_default_output();
    }

    // Build y vector
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    // Build X matrix
    let x_cols: Vec<Float64Chunked> = (0..n_cols)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_cols, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    // Check for NaN values
    for i in 0..n_rows {
        for j in 0..n_cols {
            if x[(i, j)].is_nan() {
                return separation_default_output();
            }
        }
    }
    for i in 0..y_vec.len() {
        if y[i].is_nan() {
            return separation_default_output();
        }
    }

    let check = check_count_sparsity(&x, &y);
    separation_output(&check)
}

/// Check count data (Poisson/NegBin) for sparsity-induced separation.
/// inputs[0] = y (counts), inputs[1..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=separation_check_output_dtype)]
fn pl_check_count_sparsity(inputs: &[Series]) -> PolarsResult<Series> {
    check_count_sparsity_fit(inputs)
}

// ----------------------------------------------------------------------------
// Multicollinearity / influence diagnostics
// ----------------------------------------------------------------------------

/// Build a VIF output struct (terms, vif, n_observations).
fn vif_output(terms: Vec<String>, vif: Vec<f64>, n_obs: usize) -> PolarsResult<Series> {
    let terms_inner = Series::new("item".into(), terms);
    let terms_s = Series::new("terms".into(), &[terms_inner]);
    let vif_inner = Series::new("item".into(), vif);
    let vif_s = Series::new("vif".into(), &[vif_inner]);
    let n_obs_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series("vif".into(), 1, [&terms_s, &vif_s, &n_obs_s].into_iter())
        .map(|ca| ca.into_series())
}

/// Empty/NaN output for VIF on error.
fn vif_nan_output() -> PolarsResult<Series> {
    vif_output(vec![], vec![], 0)
}

/// Public Rust-callable variant. Same input contract as the `pl_vif` expression shim.
///
/// Input contract: `[x_0, x_1, ...]` (raw features only; no `y`, no intercept flag).
/// VIF is computed per predictor, so an intercept column is not part of the input.
pub fn vif_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.is_empty() {
        return vif_nan_output();
    }
    let n_features = inputs.len();
    let n_rows = inputs[0].len();
    if n_rows < 3 || n_features == 0 {
        return vif_nan_output();
    }

    // Build X matrix from raw features.
    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    // Bail on NaN inputs.
    for i in 0..n_rows {
        for j in 0..n_features {
            if x[(i, j)].is_nan() {
                return vif_nan_output();
            }
        }
    }

    let vif_col = variance_inflation_factor(&x);
    let vif_vec: Vec<f64> = (0..vif_col.nrows()).map(|i| vif_col[i]).collect();
    let terms = build_term_names(n_features, false);

    vif_output(terms, vif_vec, n_rows)
}

/// Variance inflation factor (VIF) diagnostic expression.
/// inputs[0..] = x columns (raw features only).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=vif_output_dtype)]
fn pl_vif(inputs: &[Series]) -> PolarsResult<Series> {
    vif_fit(inputs)
}

/// Build a leverage output struct (leverage values per row, n_observations).
fn leverage_output(values: Vec<f64>, n_obs: usize) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), values);
    let lev_s = Series::new("leverage".into(), &[inner]);
    let n_obs_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series("leverage".into(), 1, [&lev_s, &n_obs_s].into_iter())
        .map(|ca| ca.into_series())
}

/// Empty/NaN output for leverage on error.
fn leverage_nan_output() -> PolarsResult<Series> {
    leverage_output(vec![], 0)
}

/// Public Rust-callable variant. Same input contract as the `pl_leverage` expression shim.
///
/// Input contract: `[with_intercept (bool scalar), x_0, x_1, ...]`.
pub fn leverage_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.is_empty() {
        return leverage_nan_output();
    }
    let with_intercept = inputs[0].bool()?.get(0).unwrap_or(true);

    let n_features = inputs.len() - 1;
    if n_features == 0 {
        return leverage_nan_output();
    }
    let n_rows = inputs[1].len();
    if n_rows < 2 {
        return leverage_nan_output();
    }

    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    for i in 0..n_rows {
        for j in 0..n_features {
            if x[(i, j)].is_nan() {
                return leverage_nan_output();
            }
        }
    }

    let lev_col = compute_leverage(&x, with_intercept);
    let values: Vec<f64> = (0..lev_col.nrows()).map(|i| lev_col[i]).collect();
    leverage_output(values, n_rows)
}

/// Leverage (hat matrix diagonal) diagnostic expression.
/// inputs[0] = with_intercept (bool), inputs[1..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=leverage_output_dtype)]
fn pl_leverage(inputs: &[Series]) -> PolarsResult<Series> {
    leverage_fit(inputs)
}

/// Build a Cook's distance output struct (one value per row, n_observations).
fn cooks_distance_output(values: Vec<f64>, n_obs: usize) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), values);
    let cooks_s = Series::new("cooks_d".into(), &[inner]);
    let n_obs_s = Series::new("n_observations".into(), &[n_obs as u32]);

    StructChunked::from_series("cooks_distance".into(), 1, [&cooks_s, &n_obs_s].into_iter())
        .map(|ca| ca.into_series())
}

/// Empty/NaN output for Cook's distance on error.
fn cooks_distance_nan_output() -> PolarsResult<Series> {
    cooks_distance_output(vec![], 0)
}

/// Public Rust-callable variant. Same input contract as the `pl_cooks_distance` expression shim.
///
/// Input contract: `[y, with_intercept (bool scalar), x_0, x_1, ...]`.
///
/// Internally fits an OLS regression to obtain residuals and MSE, then combines them
/// with the leverage values for the same design to compute Cook's distance per row.
pub fn cooks_distance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 3 {
        return cooks_distance_nan_output();
    }
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 2;

    let (x, y) = match build_xy_data(inputs, 0, 2) {
        Ok(data) => data,
        Err(_) => return cooks_distance_nan_output(),
    };

    let n_rows = x.nrows();
    if n_rows < 2 || n_features == 0 {
        return cooks_distance_nan_output();
    }

    let model = OlsRegressor::builder()
        .with_intercept(with_intercept)
        .build();
    let fitted = match model.fit(&x, &y) {
        Ok(f) => f,
        Err(_) => return cooks_distance_nan_output(),
    };

    let result = fitted.result();
    let residuals = &result.residuals;
    let mse = result.mse;

    let leverage = compute_leverage(&x, with_intercept);
    let n_params = n_features + if with_intercept { 1 } else { 0 };

    let cooks = cooks_distance(residuals, &leverage, mse, n_params);
    let values: Vec<f64> = (0..cooks.nrows()).map(|i| cooks[i]).collect();
    cooks_distance_output(values, n_rows)
}

/// Cook's distance diagnostic expression.
/// inputs[0] = y, inputs[1] = with_intercept (bool), inputs[2..] = x columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=cooks_distance_output_dtype)]
fn pl_cooks_distance(inputs: &[Series]) -> PolarsResult<Series> {
    cooks_distance_fit(inputs)
}

/// Build a residual-diagnostic output struct (one value per row, n_observations).
fn residual_diag_output(values: Vec<f64>, n_obs: usize) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), values);
    let r_s = Series::new("residuals".into(), &[inner]);
    let n_obs_s = Series::new("n_observations".into(), &[n_obs as u32]);
    StructChunked::from_series(
        "residual_diagnostics".into(),
        1,
        [&r_s, &n_obs_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

fn residual_diag_nan_output() -> PolarsResult<Series> {
    residual_diag_output(vec![], 0)
}

/// Internal helper: fit OLS and return (residuals, leverage, mse, n_params, n_rows).
/// Returns None on any failure.
fn fit_ols_for_residual_diag(inputs: &[Series]) -> Option<OlsResidualContext> {
    if inputs.len() < 3 {
        return None;
    }
    let with_intercept = inputs[1].bool().ok()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 2;
    let (x, y) = build_xy_data(inputs, 0, 2).ok()?;
    let n_rows = x.nrows();
    if n_rows < 2 || n_features == 0 {
        return None;
    }
    let model = OlsRegressor::builder()
        .with_intercept(with_intercept)
        .build();
    let fitted = model.fit(&x, &y).ok()?;
    let residuals = fitted.result().residuals.clone();
    let mse = fitted.result().mse;
    let leverage = compute_leverage(&x, with_intercept);
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    Some((residuals, leverage, mse, n_params, n_rows))
}

/// Standardized residuals (r_i / sqrt(MSE)).
///
/// Input contract: `[y, with_intercept (bool), x_0, ...]`.
pub fn standardized_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (residuals, _leverage, mse, _n_params, n_rows) = match fit_ols_for_residual_diag(inputs) {
        Some(v) => v,
        None => return residual_diag_nan_output(),
    };
    let r = standardized_residuals(&residuals, mse);
    let values: Vec<f64> = (0..r.nrows()).map(|i| r[i]).collect();
    residual_diag_output(values, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_standardized_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    standardized_residuals_fit(inputs)
}

/// Internally studentized residuals: r_i / sqrt(MSE * (1 - h_ii)).
///
/// Input contract: `[y, with_intercept (bool), x_0, ...]`.
pub fn studentized_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (residuals, leverage, mse, _n_params, n_rows) = match fit_ols_for_residual_diag(inputs) {
        Some(v) => v,
        None => return residual_diag_nan_output(),
    };
    let r = studentized_residuals(&residuals, &leverage, mse);
    let values: Vec<f64> = (0..r.nrows()).map(|i| r[i]).collect();
    residual_diag_output(values, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_studentized_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    studentized_residuals_fit(inputs)
}

/// Externally studentized residuals (leave-one-out): follow a t-distribution
/// with `n - p - 1` degrees of freedom.
///
/// Input contract: `[y, with_intercept (bool), x_0, ...]`.
pub fn externally_studentized_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (residuals, leverage, mse, n_params, n_rows) = match fit_ols_for_residual_diag(inputs) {
        Some(v) => v,
        None => return residual_diag_nan_output(),
    };
    let r = externally_studentized_residuals(&residuals, &leverage, mse, n_params);
    let values: Vec<f64> = (0..r.nrows()).map(|i| r[i]).collect();
    residual_diag_output(values, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_externally_studentized_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    externally_studentized_residuals_fit(inputs)
}

/// Boolean outlier mask from studentized residuals.
///
/// Input contract: `[y, with_intercept (bool), threshold (f64), x_0, ...]`.
/// Returns one boolean per row plus the total outlier count.
pub fn residual_outliers_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return residual_outliers_nan_output();
    }
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let threshold = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(2.0);
    let n_features = inputs.len() - 3;
    // Build the input slice expected by the OLS fit helper: [y, with_intercept, x...]
    let mut fit_inputs: Vec<Series> = Vec::with_capacity(2 + n_features);
    fit_inputs.push(inputs[0].clone());
    fit_inputs.push(inputs[1].clone());
    fit_inputs.extend(inputs[3..].iter().cloned());

    let (residuals, leverage, mse, _n_params, n_rows) = match fit_ols_for_residual_diag(&fit_inputs)
    {
        Some(v) => v,
        None => return residual_outliers_nan_output(),
    };
    let _ = with_intercept; // already consumed by the helper
    let stud = studentized_residuals(&residuals, &leverage, mse);
    let outlier_idx = residual_outliers(&stud, threshold);
    let mut mask = vec![false; n_rows];
    for i in outlier_idx.iter() {
        if *i < n_rows {
            mask[*i] = true;
        }
    }
    let n_outliers = mask.iter().filter(|&&b| b).count();
    residual_outliers_output(mask, n_outliers, n_rows)
}

fn residual_outliers_output(
    mask: Vec<bool>,
    n_outliers: usize,
    n_obs: usize,
) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), mask);
    let m_s = Series::new("is_outlier".into(), &[inner]);
    let no_s = Series::new("n_outliers".into(), &[n_outliers as u32]);
    let nobs_s = Series::new("n_observations".into(), &[n_obs as u32]);
    StructChunked::from_series("outliers".into(), 1, [&m_s, &no_s, &nobs_s].into_iter())
        .map(|ca| ca.into_series())
}

fn residual_outliers_nan_output() -> PolarsResult<Series> {
    residual_outliers_output(vec![], 0, 0)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=outlier_mask_output_dtype)]
fn pl_residual_outliers(inputs: &[Series]) -> PolarsResult<Series> {
    residual_outliers_fit(inputs)
}

// ============================================================================
// Influence diagnostics (issue #27 batch 3)
//
// dffits, influential_cooks, influential_dffits, high_leverage_points.
// Each fits OLS internally (except high_leverage which only needs X).
// ============================================================================

fn dffits_output(values: Vec<f64>, n_obs: usize) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), values);
    let d_s = Series::new("dffits".into(), &[inner]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);
    StructChunked::from_series("dffits_diag".into(), 1, [&d_s, &n_s].into_iter())
        .map(|ca| ca.into_series())
}

fn dffits_nan_output() -> PolarsResult<Series> {
    dffits_output(vec![], 0)
}

fn influence_mask_output(
    mask: Vec<bool>,
    n_influential: usize,
    n_obs: usize,
) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), mask);
    let m_s = Series::new("is_influential".into(), &[inner]);
    let ni_s = Series::new("n_influential".into(), &[n_influential as u32]);
    let nobs_s = Series::new("n_observations".into(), &[n_obs as u32]);
    StructChunked::from_series("influence".into(), 1, [&m_s, &ni_s, &nobs_s].into_iter())
        .map(|ca| ca.into_series())
}

fn influence_mask_nan_output() -> PolarsResult<Series> {
    influence_mask_output(vec![], 0, 0)
}

/// DFFITS per row: scaled change in fitted value if observation i were dropped.
///
/// Input contract: `[y, with_intercept (bool), x_0, ...]`.
pub fn dffits_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (residuals, leverage, mse, n_params, n_rows) = match fit_ols_for_residual_diag(inputs) {
        Some(v) => v,
        None => return dffits_nan_output(),
    };
    let d = dffits(&residuals, &leverage, mse, n_params);
    let values: Vec<f64> = (0..d.nrows()).map(|i| d[i]).collect();
    dffits_output(values, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=dffits_output_dtype)]
fn pl_dffits(inputs: &[Series]) -> PolarsResult<Series> {
    dffits_fit(inputs)
}

/// Influential observations by Cook's distance threshold (default 4/n).
///
/// Input contract: `[y, with_intercept (bool), threshold (f64|null), x_0, ...]`.
pub fn influential_cooks_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return influence_mask_nan_output();
    }
    let threshold = super::inputs::as_f64(&inputs[2])?.get(0);
    // Build the cooks_distance contract from our own inputs.
    let mut cd_inputs: Vec<Series> = Vec::with_capacity(2 + inputs.len() - 3);
    cd_inputs.push(inputs[0].clone());
    cd_inputs.push(inputs[1].clone());
    cd_inputs.extend(inputs[3..].iter().cloned());

    let (residuals, leverage, mse, n_params, n_rows) = match fit_ols_for_residual_diag(&cd_inputs) {
        Some(v) => v,
        None => return influence_mask_nan_output(),
    };
    let cooks = cooks_distance(&residuals, &leverage, mse, n_params);
    let idx = influential_cooks(&cooks, threshold);
    let mut mask = vec![false; n_rows];
    for i in idx.iter() {
        if *i < n_rows {
            mask[*i] = true;
        }
    }
    let n_inf = mask.iter().filter(|&&b| b).count();
    influence_mask_output(mask, n_inf, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=influence_mask_output_dtype)]
fn pl_influential_cooks(inputs: &[Series]) -> PolarsResult<Series> {
    influential_cooks_fit(inputs)
}

/// Influential observations by DFFITS threshold (default 2 * sqrt(p/n)).
///
/// Input contract: `[y, with_intercept (bool), threshold (f64|null), x_0, ...]`.
pub fn influential_dffits_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return influence_mask_nan_output();
    }
    let threshold = super::inputs::as_f64(&inputs[2])?.get(0);
    let mut cd_inputs: Vec<Series> = Vec::with_capacity(2 + inputs.len() - 3);
    cd_inputs.push(inputs[0].clone());
    cd_inputs.push(inputs[1].clone());
    cd_inputs.extend(inputs[3..].iter().cloned());

    let (residuals, leverage, mse, n_params, n_rows) = match fit_ols_for_residual_diag(&cd_inputs) {
        Some(v) => v,
        None => return influence_mask_nan_output(),
    };
    let d = dffits(&residuals, &leverage, mse, n_params);
    let idx = influential_dffits(&d, n_params, threshold);
    let mut mask = vec![false; n_rows];
    for i in idx.iter() {
        if *i < n_rows {
            mask[*i] = true;
        }
    }
    let n_inf = mask.iter().filter(|&&b| b).count();
    influence_mask_output(mask, n_inf, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=influence_mask_output_dtype)]
fn pl_influential_dffits(inputs: &[Series]) -> PolarsResult<Series> {
    influential_dffits_fit(inputs)
}

/// High-leverage points (default threshold 2 * p / n).
///
/// Input contract: `[with_intercept (bool), threshold (f64|null), x_0, ...]`.
/// No y is needed.
pub fn high_leverage_points_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 3 {
        return influence_mask_nan_output();
    }
    let with_intercept = inputs[0].bool()?.get(0).unwrap_or(true);
    let threshold = super::inputs::as_f64(&inputs[1])?.get(0);
    let n_features = inputs.len() - 2;
    let n_rows = inputs[2].len();
    if n_rows < 2 || n_features == 0 {
        return influence_mask_nan_output();
    }

    // Build X matrix
    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[2 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(0.0)
    });
    let leverage = compute_leverage(&x, with_intercept);
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let idx = high_leverage_points(&leverage, n_params, threshold);
    let mut mask = vec![false; n_rows];
    for i in idx.iter() {
        if *i < n_rows {
            mask[*i] = true;
        }
    }
    let n_inf = mask.iter().filter(|&&b| b).count();
    influence_mask_output(mask, n_inf, n_rows)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=influence_mask_output_dtype)]
fn pl_high_leverage_points(inputs: &[Series]) -> PolarsResult<Series> {
    high_leverage_points_fit(inputs)
}

// ============================================================================
// Multicollinearity + dispersion (issue #27 batch 4)
//
// high_vif_predictors, generalized_vif, pearson_chi_squared_logistic,
// pearson_chi_squared_poisson.
// ============================================================================

fn vif_mask_output(mask: Vec<bool>, n_high: usize, n_features: usize) -> PolarsResult<Series> {
    let inner = Series::new("item".into(), mask);
    let m_s = Series::new("is_high".into(), &[inner]);
    let nh_s = Series::new("n_high".into(), &[n_high as u32]);
    let nf_s = Series::new("n_features".into(), &[n_features as u32]);
    StructChunked::from_series("vif_mask".into(), 1, [&m_s, &nh_s, &nf_s].into_iter())
        .map(|ca| ca.into_series())
}

fn vif_mask_nan_output() -> PolarsResult<Series> {
    vif_mask_output(vec![], 0, 0)
}

fn gvif_output(terms: &[GvifTerm]) -> PolarsResult<Series> {
    let gvif: Vec<f64> = terms.iter().map(|t| t.gvif).collect();
    let df: Vec<u32> = terms.iter().map(|t| t.df as u32).collect();
    let adj: Vec<f64> = terms.iter().map(|t| t.adjusted_gvif).collect();
    let g_s = Series::new("gvif".into(), &[Series::new("item".into(), gvif)]);
    let ng_s = Series::new("n_groups".into(), &[terms.len() as u32]);
    let df_s = Series::new("df".into(), &[Series::new("item".into(), df)]);
    let adj_s = Series::new("adjusted_gvif".into(), &[Series::new("item".into(), adj)]);
    StructChunked::from_series("gvif".into(), 1, [&g_s, &ng_s, &df_s, &adj_s].into_iter())
        .map(|ca| ca.into_series())
}

fn gvif_nan_output() -> PolarsResult<Series> {
    gvif_output(&[])
}

fn chi_squared_output(chi_squared: f64, df_resid: usize, n_obs: usize) -> PolarsResult<Series> {
    let c_s = Series::new("chi_squared".into(), &[chi_squared]);
    let df_s = Series::new("df_resid".into(), &[df_resid as u32]);
    let n_s = Series::new("n_observations".into(), &[n_obs as u32]);
    StructChunked::from_series("chi_squared".into(), 1, [&c_s, &df_s, &n_s].into_iter())
        .map(|ca| ca.into_series())
}

fn chi_squared_nan_output() -> PolarsResult<Series> {
    chi_squared_output(f64::NAN, 0, 0)
}

fn dispersion_output(value: f64) -> PolarsResult<Series> {
    let s = Series::new("dispersion".into(), &[value]);
    StructChunked::from_series("dispersion".into(), 1, [&s].into_iter()).map(|ca| ca.into_series())
}

fn dispersion_nan_output() -> PolarsResult<Series> {
    dispersion_output(f64::NAN)
}

/// High-VIF predictors boolean mask.
///
/// Input contract: `[threshold (f64), x_0, x_1, ...]`.
/// Returns a struct{is_high: List<Boolean>, n_high: UInt32, n_features: UInt32}
/// where `n_features` is the number of input predictors and `is_high[j]` is
/// true when VIF_j exceeds the threshold.
pub fn high_vif_predictors_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return vif_mask_nan_output();
    }
    let threshold = match super::inputs::as_f64(&inputs[0])?.get(0) {
        Some(t) => t,
        None => return vif_mask_nan_output(),
    };
    let n_features = inputs.len() - 1;
    let n_rows = inputs[1].len();
    if n_rows < 3 || n_features == 0 {
        return vif_mask_nan_output();
    }

    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    for i in 0..n_rows {
        for j in 0..n_features {
            if x[(i, j)].is_nan() {
                return vif_mask_nan_output();
            }
        }
    }

    let vif_col = variance_inflation_factor(&x);
    let idx = high_vif_predictors(&vif_col, threshold);
    let mut mask = vec![false; n_features];
    for i in idx.iter() {
        if *i < n_features {
            mask[*i] = true;
        }
    }
    let n_high = mask.iter().filter(|&&b| b).count();
    vif_mask_output(mask, n_high, n_features)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=vif_mask_output_dtype)]
fn pl_high_vif_predictors(inputs: &[Series]) -> PolarsResult<Series> {
    high_vif_predictors_fit(inputs)
}

/// Generalized VIF (GVIF) for grouped predictors (categorical expansions).
///
/// Input contract: `[group_sizes (Utf8 — comma-separated, e.g. "1,1,2"), x_0, ...]`.
/// Returns a struct{gvif: List<Float64>, n_groups: UInt32}. If the parsed
/// group sizes do not sum to the number of input feature columns, returns NaN.
pub fn generalized_vif_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 2 {
        return gvif_nan_output();
    }
    let group_sizes_str = match inputs[0].str()?.get(0) {
        Some(s) => s,
        None => return gvif_nan_output(),
    };
    let group_sizes: Vec<usize> = match group_sizes_str
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(v) => v,
        Err(_) => return gvif_nan_output(),
    };

    let n_features = inputs.len() - 1;
    let n_rows = inputs[1].len();
    if n_rows < 3 || n_features == 0 || group_sizes.is_empty() {
        return gvif_nan_output();
    }
    if group_sizes.iter().sum::<usize>() != n_features {
        return gvif_nan_output();
    }

    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[1 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x = Mat::from_fn(n_rows, n_features, |row, col| {
        x_cols[col].get(row).unwrap_or(f64::NAN)
    });

    for i in 0..n_rows {
        for j in 0..n_features {
            if x[(i, j)].is_nan() {
                return gvif_nan_output();
            }
        }
    }

    gvif_output(&generalized_vif_terms(&x, &group_sizes))
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=gvif_output_dtype)]
fn pl_generalized_vif(inputs: &[Series]) -> PolarsResult<Series> {
    generalized_vif_fit(inputs)
}

/// Pearson chi-squared goodness-of-fit statistic from a logistic regression fit.
///
/// Computes Σ pearson_residual² along with the residual degrees of freedom
/// (n - p where p includes the intercept when present).
///
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn pearson_chi_squared_logistic_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return chi_squared_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return chi_squared_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let df_resid = n.saturating_sub(n_params);
    let model = build_binomial_logit(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let pr = f.pearson_residuals();
            let chi2: f64 = (0..pr.nrows()).map(|i| pr[i] * pr[i]).sum();
            chi_squared_output(chi2, df_resid, n)
        }
        Err(_) => chi_squared_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=chi_squared_output_dtype)]
fn pl_pearson_chi_squared_logistic(inputs: &[Series]) -> PolarsResult<Series> {
    pearson_chi_squared_logistic_fit(inputs)
}

/// Pearson chi-squared goodness-of-fit statistic from a Poisson regression fit.
///
/// Computes Σ pearson_residual² along with the residual degrees of freedom
/// (n - p where p includes the intercept when present).
///
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn pearson_chi_squared_poisson_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return chi_squared_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return chi_squared_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let df_resid = n.saturating_sub(n_params);
    let model = build_poisson_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let pr = f.pearson_residuals();
            let chi2: f64 = (0..pr.nrows()).map(|i| pr[i] * pr[i]).sum();
            chi_squared_output(chi2, df_resid, n)
        }
        Err(_) => chi_squared_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=chi_squared_output_dtype)]
fn pl_pearson_chi_squared_poisson(inputs: &[Series]) -> PolarsResult<Series> {
    pearson_chi_squared_poisson_fit(inputs)
}

// ============================================================================
// GLM Expressions
// ============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_logistic` expression shim.
pub fn logistic_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = BinomialRegressor::logistic().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Logistic regression expression.
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_logistic(inputs: &[Series]) -> PolarsResult<Series> {
    logistic_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_poisson` expression shim.
pub fn poisson_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = PoissonRegressor::builder().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Poisson regression expression.
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_poisson(inputs: &[Series]) -> PolarsResult<Series> {
    poisson_fit(inputs)
}

// ============================================================================
// GLM residual diagnostics (issue #27 batch 2)
//
// Each expression fits the requested GLM family internally and returns the
// per-observation residual vector. Input contract matches the base fit:
//   [y, lambda (f64), with_intercept (bool), x_0, ...]
// Output shape: struct{residuals: List<Float64>, n_observations: UInt32}.
// ============================================================================

fn build_binomial_logit(lambda: f64, with_intercept: bool) -> BinomialRegressor {
    let mut b = BinomialRegressor::logistic().with_intercept(with_intercept);
    if lambda > 0.0 {
        b = b.lambda(lambda);
    }
    b.build()
}

fn build_poisson_log(lambda: f64, with_intercept: bool) -> PoissonRegressor {
    let mut b = PoissonRegressor::builder().with_intercept(with_intercept);
    if lambda > 0.0 {
        b = b.lambda(lambda);
    }
    b.build()
}

fn build_gamma_log(lambda: f64, with_intercept: bool) -> GammaRegressor {
    let mut b = GammaRegressor::builder()
        .with_intercept(with_intercept)
        .error_on_non_convergence(false);
    if lambda > 0.0 {
        b = b.lambda(lambda);
    }
    b.build()
}

/// Logistic Pearson residuals.
pub fn logistic_pearson_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_binomial_logit(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.pearson_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_logistic_pearson_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    logistic_pearson_residuals_fit(inputs)
}

/// Logistic deviance residuals.
pub fn logistic_deviance_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_binomial_logit(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.deviance_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_logistic_deviance_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    logistic_deviance_residuals_fit(inputs)
}

/// Logistic working residuals (IRLS adjusted-dependent-variable residuals).
pub fn logistic_working_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_binomial_logit(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.working_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_logistic_working_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    logistic_working_residuals_fit(inputs)
}

/// Poisson Pearson residuals.
pub fn poisson_pearson_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_poisson_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.pearson_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_poisson_pearson_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    poisson_pearson_residuals_fit(inputs)
}

/// Poisson deviance residuals.
pub fn poisson_deviance_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_poisson_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.deviance_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_poisson_deviance_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    poisson_deviance_residuals_fit(inputs)
}

/// Poisson working residuals.
pub fn poisson_working_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let model = build_poisson_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => residual_diag_output(col_to_vec(&f.working_residuals()), n),
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_poisson_working_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    poisson_working_residuals_fit(inputs)
}

// ============================================================================
// Gamma GLM diagnostic expressions (REGR-05)
//
// All five share the same input contract as the Gamma fit expression:
//   [y, lambda (f64), with_intercept (bool), x_0, ...]
// The two standardized-residual expressions return per-row residuals
// (residual_diag_output_dtype).  The three scalar expressions return a
// one-row struct (dispersion_output_dtype for deviance/pearson dispersion;
// chi_squared_output_dtype for the chi-squared stat).
// ============================================================================

/// Gamma GLM dispersion estimate via the deviance method: φ̂ = D / (n − p).
///
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn gamma_dispersion_deviance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return dispersion_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len().saturating_sub(3);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return dispersion_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let model = build_gamma_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let mu = f.inner().result().fitted_values.clone();
            let y_slice: Vec<f64> = (0..n).map(|i| y[i]).collect();
            let mu_slice: Vec<f64> = (0..n).map(|i| mu[i]).collect();
            let family = TweedieFamily::gamma();
            let phi = estimate_dispersion_deviance(&y_slice, &mu_slice, &family, n_params);
            dispersion_output(phi)
        }
        Err(_) => dispersion_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=dispersion_output_dtype)]
fn pl_gamma_dispersion_deviance(inputs: &[Series]) -> PolarsResult<Series> {
    gamma_dispersion_deviance_fit(inputs)
}

/// Gamma GLM dispersion estimate via Pearson's method: φ̂ = X² / (n − p).
///
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn gamma_dispersion_pearson_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return dispersion_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len().saturating_sub(3);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return dispersion_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let model = build_gamma_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let mu = f.inner().result().fitted_values.clone();
            let y_slice: Vec<f64> = (0..n).map(|i| y[i]).collect();
            let mu_slice: Vec<f64> = (0..n).map(|i| mu[i]).collect();
            let family = TweedieFamily::gamma();
            let phi = estimate_dispersion_pearson(&y_slice, &mu_slice, &family, n_params);
            dispersion_output(phi)
        }
        Err(_) => dispersion_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=dispersion_output_dtype)]
fn pl_gamma_dispersion_pearson(inputs: &[Series]) -> PolarsResult<Series> {
    gamma_dispersion_pearson_fit(inputs)
}

/// Gamma GLM Pearson chi-squared goodness-of-fit statistic: Σ (y − μ)² / V(μ).
///
/// Returns a struct{chi_squared, df_resid, n_observations}.
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn gamma_pearson_chi_squared_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return chi_squared_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len().saturating_sub(3);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return chi_squared_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let df_resid = n.saturating_sub(n_params);
    let model = build_gamma_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let mu = f.inner().result().fitted_values.clone();
            let y_slice: Vec<f64> = (0..n).map(|i| y[i]).collect();
            let mu_slice: Vec<f64> = (0..n).map(|i| mu[i]).collect();
            let family = TweedieFamily::gamma();
            let chi2 = pearson_chi_squared(&y_slice, &mu_slice, &family);
            chi_squared_output(chi2, df_resid, n)
        }
        Err(_) => chi_squared_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=chi_squared_output_dtype)]
fn pl_gamma_pearson_chi_squared(inputs: &[Series]) -> PolarsResult<Series> {
    gamma_pearson_chi_squared_fit(inputs)
}

/// Gamma GLM standardized Pearson residuals: r_P / sqrt(φ · (1 − h_ii)).
///
/// Fits a Gamma GLM internally to obtain μ̂ and leverage h_ii, then computes
/// the Pearson-method dispersion estimate φ̂ before standardizing.
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn gamma_standardized_pearson_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return residual_diag_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len().saturating_sub(3);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let model = build_gamma_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let mu = f.inner().result().fitted_values.clone();
            let y_slice: Vec<f64> = (0..n).map(|i| y[i]).collect();
            let mu_slice: Vec<f64> = (0..n).map(|i| mu[i]).collect();
            let family = TweedieFamily::gamma();
            let dispersion = estimate_dispersion_pearson(&y_slice, &mu_slice, &family, n_params);
            let leverage = compute_leverage(&x, with_intercept);
            let resid = standardized_pearson_residuals(&y, &mu, &family, &leverage, dispersion);
            residual_diag_output(col_to_vec(&resid), n)
        }
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_gamma_standardized_pearson_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    gamma_standardized_pearson_residuals_fit(inputs)
}

/// Gamma GLM standardized deviance residuals: r_D / sqrt(φ · (1 − h_ii)).
///
/// Fits a Gamma GLM internally to obtain μ̂ and leverage h_ii, then computes
/// the deviance-method dispersion estimate φ̂ before standardizing.
/// Input contract: `[y, lambda (f64), with_intercept (bool), x_0, ...]`.
pub fn gamma_standardized_deviance_residuals_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return residual_diag_nan_output();
    }
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len().saturating_sub(3);
    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(d) => d,
        Err(_) => return residual_diag_nan_output(),
    };
    let n = y.nrows();
    let n_params = n_features + if with_intercept { 1 } else { 0 };
    let model = build_gamma_log(lambda, with_intercept);
    match model.fit(&x, &y) {
        Ok(f) => {
            let mu = f.inner().result().fitted_values.clone();
            let y_slice: Vec<f64> = (0..n).map(|i| y[i]).collect();
            let mu_slice: Vec<f64> = (0..n).map(|i| mu[i]).collect();
            let family = TweedieFamily::gamma();
            let dispersion = estimate_dispersion_deviance(&y_slice, &mu_slice, &family, n_params);
            let leverage = compute_leverage(&x, with_intercept);
            let resid = standardized_deviance_residuals(&y, &mu, &family, &leverage, dispersion);
            residual_diag_output(col_to_vec(&resid), n)
        }
        Err(_) => residual_diag_nan_output(),
    }
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=residual_diag_output_dtype)]
fn pl_gamma_standardized_deviance_residuals(inputs: &[Series]) -> PolarsResult<Series> {
    gamma_standardized_deviance_residuals_fit(inputs)
}

/// Named kwargs for the Negative Binomial fit/summary shims (additive — default
/// matches the pre-existing behaviour of dispersion fixed at 1.0).
#[derive(Deserialize, Default, Clone, Debug)]
pub struct NegativeBinomialKwargs {
    /// Whether to scale the coefficient covariance by the Pearson chi2/df
    /// dispersion estimate (R `summary.glm` convention for
    /// `family = negative.binomial(theta)`). Default `false` keeps dispersion
    /// fixed at 1.0 (`MASS::glm.nb` convention).
    #[serde(default)]
    pub estimate_dispersion: bool,
}

/// Named kwargs for the Negative Binomial predict shim: output-column `prefix`
/// plus the `estimate_dispersion` option (affects interval width only, not the
/// point prediction).
#[derive(Deserialize, Clone, Debug)]
pub struct NegativeBinomialPredictKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// See [`NegativeBinomialKwargs::estimate_dispersion`].
    #[serde(default)]
    pub estimate_dispersion: bool,
}

/// Kwargs of the Negative Binomial predict shim: [`NegativeBinomialPredictKwargs`]
/// plus `se` (append `{prefix}_se`, the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`).
#[derive(Deserialize, Clone, Debug)]
pub struct NegativeBinomialPredictSeKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// See [`NegativeBinomialKwargs::estimate_dispersion`].
    #[serde(default)]
    pub estimate_dispersion: bool,
    /// Append the standard error of the predicted mean as `{prefix}_se`.
    #[serde(default)]
    pub se: bool,
}

/// Public Rust-callable variant. Same input contract as the `pl_negative_binomial` expression shim.
pub fn negative_binomial_fit(inputs: &[Series]) -> PolarsResult<Series> {
    negative_binomial_fit_with(inputs, &NegativeBinomialKwargs::default())
}

/// Additive variant of [`negative_binomial_fit`] taking the named
/// `estimate_dispersion` option. Same positional input contract.
pub fn negative_binomial_fit_with(
    inputs: &[Series],
    kwargs: &NegativeBinomialKwargs,
) -> PolarsResult<Series> {
    let theta = super::inputs::as_f64(&inputs[1])?.get(0);
    let lambda = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = NegativeBinomialRegressor::builder()
        .with_intercept(with_intercept)
        .estimate_dispersion(kwargs.estimate_dispersion);

    if let Some(t) = theta {
        builder = builder.theta(t).estimate_theta(false);
    } else {
        builder = builder.estimate_theta(true);
    }

    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Negative Binomial regression expression.
/// inputs[0] = y, inputs[1] = theta (optional), inputs[2] = lambda (L2 regularization), inputs[3] = with_intercept, inputs[4..] = x columns
/// kwargs: `estimate_dispersion` (named, additive — see [`NegativeBinomialKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_negative_binomial(inputs: &[Series], kwargs: NegativeBinomialKwargs) -> PolarsResult<Series> {
    negative_binomial_fit_with(inputs, &kwargs)
}

/// Named kwargs of the Tweedie fit / summary shims (additive; the default
/// keeps the canonical link `link_power = 1 - var_power`).
#[derive(Deserialize, Default, Clone, Debug)]
pub struct TweedieKwargs {
    /// Link power `q` (`η = μ^q`, `q = 0` is log). `None`: canonical link.
    #[serde(default)]
    pub link_power: Option<f64>,
}

/// Public Rust-callable variant. Same input contract as the `pl_tweedie` expression shim.
pub fn tweedie_fit(inputs: &[Series]) -> PolarsResult<Series> {
    tweedie_fit_with(inputs, &TweedieKwargs::default())
}

/// Additive variant of [`tweedie_fit`] taking the named `link_power` option.
/// Same positional input contract.
pub fn tweedie_fit_with(inputs: &[Series], kwargs: &TweedieKwargs) -> PolarsResult<Series> {
    let var_power = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.5);
    let lambda = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = TweedieRegressor::builder()
        .var_power(var_power)
        .with_intercept(with_intercept);

    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    if let Some(q) = kwargs.link_power {
        builder = builder.link_power(q);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Tweedie regression expression.
/// inputs[0] = y, inputs[1] = var_power, inputs[2] = lambda (L2 regularization), inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_tweedie(inputs: &[Series], kwargs: TweedieKwargs) -> PolarsResult<Series> {
    tweedie_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_probit` expression shim.
pub fn probit_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = BinomialRegressor::probit().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Probit regression expression.
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_probit(inputs: &[Series]) -> PolarsResult<Series> {
    probit_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cloglog` expression shim.
pub fn cloglog_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let mut builder = BinomialRegressor::cloglog().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// Complementary log-log regression expression.
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_cloglog(inputs: &[Series]) -> PolarsResult<Series> {
    cloglog_fit(inputs)
}

// ============================================================================
// Augment (per-observation diagnostics) — issue #66, UPST-09
//
// `anofox_regression::diagnostics::augment`/`augment_with` as one combined,
// row-aligned expression (`returns_scalar=False`, one struct per input row)
// for every `Augmentable` model: ols, wls, logistic, probit, cloglog, poisson,
// negative_binomial, tweedie, gamma. Mirrors `shrinkage.rs`'s `eb_shrink_fit`
// row-scatter pattern: rows with a null/non-finite y, x, or (for wls) weight
// are excluded from the fit and come back as NaN in every field; the
// remaining rows equal a fit without them.
// ============================================================================

/// Named kwargs for the `pl_augment` expression shim.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct AugmentKwargs {
    /// Which model to fit: "ols", "wls", "logistic", "probit", "cloglog",
    /// "poisson", "negative_binomial", "tweedie", or "gamma".
    pub model: String,
    /// Residual type: "response", "pearson", or "deviance". `None` uses the
    /// upstream default (response for linear models, deviance for GLMs).
    pub residual_type: Option<String>,
    /// Whether to include an intercept term.
    pub with_intercept: bool,
    /// Fixed negative-binomial theta (dispersion); `None` estimates it.
    pub theta: Option<f64>,
    /// Tweedie variance power (0=Gaussian, 1=Poisson, 2=Gamma, 3=Inverse Gaussian).
    pub var_power: f64,
    /// Tweedie link power (`model="tweedie"` only); `None` uses
    /// `TweedieRegressorBuilder`'s own canonical-link default (`1 -
    /// var_power`), matching `ps.tweedie()` and `Tweedie(link_power=None)`.
    pub link_power: Option<f64>,
    /// Maximum IRLS iterations for the GLM models.
    pub max_iter: usize,
    /// Convergence tolerance for the GLM models.
    pub tol: f64,
}

impl Default for AugmentKwargs {
    fn default() -> Self {
        Self {
            model: "ols".to_string(),
            residual_type: None,
            with_intercept: true,
            theta: None,
            var_power: 1.5,
            link_power: None,
            max_iter: 100,
            tol: 1e-8,
        }
    }
}

/// Parse an `augment` residual-type name (case-insensitive): "response",
/// "pearson", or "deviance".
pub fn parse_residual_type(s: &str) -> Result<ResidualType, String> {
    match s.to_lowercase().as_str() {
        "response" => Ok(ResidualType::Response),
        "pearson" => Ok(ResidualType::Pearson),
        "deviance" => Ok(ResidualType::Deviance),
        other => Err(format!(
            "unknown residual_type '{other}' (expected 'response', 'pearson', or 'deviance')"
        )),
    }
}

/// Output dtype for `pl_augment`: one combined struct of the seven
/// `broom::augment` fields, in order, followed by the four leave-one-out
/// fields (`loo_residual`, `loo_fitted` for the linear models;
/// `approx_loo_fitted`, `approx_loo_residual` for the GLMs).
#[cfg(feature = "python")]
fn augment_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("fitted".into(), DataType::Float64),
        Field::new("residual".into(), DataType::Float64),
        Field::new("std_residual".into(), DataType::Float64),
        Field::new("stud_residual".into(), DataType::Float64),
        Field::new("leverage".into(), DataType::Float64),
        Field::new("cooks_d".into(), DataType::Float64),
        Field::new("dffits".into(), DataType::Float64),
        Field::new("loo_residual".into(), DataType::Float64),
        Field::new("loo_fitted".into(), DataType::Float64),
        Field::new("approx_loo_fitted".into(), DataType::Float64),
        Field::new("approx_loo_residual".into(), DataType::Float64),
    ];
    Ok(Field::new("augment".into(), DataType::Struct(fields)))
}

/// Scatter the `n_valid`-length `Augment` fields back into `n_rows`-length
/// per-field vectors (NaN for rows excluded from the fit) and build the
/// output struct. `None` gives NaN in every field.
fn augment_output(
    n_rows: usize,
    valid_indices: &[usize],
    a: Option<&Augment>,
) -> PolarsResult<Series> {
    let mut fitted = vec![f64::NAN; n_rows];
    let mut residual = vec![f64::NAN; n_rows];
    let mut std_residual = vec![f64::NAN; n_rows];
    let mut stud_residual = vec![f64::NAN; n_rows];
    let mut leverage = vec![f64::NAN; n_rows];
    let mut cooks_d = vec![f64::NAN; n_rows];
    let mut dffits_v = vec![f64::NAN; n_rows];
    let mut loo_residual = vec![f64::NAN; n_rows];
    let mut loo_fitted = vec![f64::NAN; n_rows];
    let mut approx_loo_fitted = vec![f64::NAN; n_rows];
    let mut approx_loo_residual = vec![f64::NAN; n_rows];
    for (k, &i) in valid_indices.iter().enumerate() {
        let Some(a) = a else { break };
        fitted[i] = a.fitted[k];
        residual[i] = a.residual[k];
        std_residual[i] = a.std_residual[k];
        stud_residual[i] = a.stud_residual[k];
        leverage[i] = a.leverage[k];
        cooks_d[i] = a.cooks_d[k];
        dffits_v[i] = a.dffits[k];
        loo_residual[i] = a.loo_residual[k];
        loo_fitted[i] = a.loo_fitted[k];
        approx_loo_fitted[i] = a.approx_loo_fitted[k];
        approx_loo_residual[i] = a.approx_loo_residual[k];
    }

    let fitted_s = Series::new("fitted".into(), fitted);
    let residual_s = Series::new("residual".into(), residual);
    let std_residual_s = Series::new("std_residual".into(), std_residual);
    let stud_residual_s = Series::new("stud_residual".into(), stud_residual);
    let leverage_s = Series::new("leverage".into(), leverage);
    let cooks_d_s = Series::new("cooks_d".into(), cooks_d);
    let dffits_s = Series::new("dffits".into(), dffits_v);
    let loo_residual_s = Series::new("loo_residual".into(), loo_residual);
    let loo_fitted_s = Series::new("loo_fitted".into(), loo_fitted);
    let approx_loo_fitted_s = Series::new("approx_loo_fitted".into(), approx_loo_fitted);
    let approx_loo_residual_s = Series::new("approx_loo_residual".into(), approx_loo_residual);

    StructChunked::from_series(
        "augment".into(),
        n_rows,
        [
            &fitted_s,
            &residual_s,
            &std_residual_s,
            &stud_residual_s,
            &leverage_s,
            &cooks_d_s,
            &dffits_s,
            &loo_residual_s,
            &loo_fitted_s,
            &approx_loo_fitted_s,
            &approx_loo_residual_s,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// `n_rows` of NaN in every field — degenerate input (no valid rows, or no
/// feature columns) stays aligned with the input, never an exception.
fn augment_nan_output(n_rows: usize) -> PolarsResult<Series> {
    augment_output(n_rows, &[], None)
}

/// Public Rust-callable variant. Same input contract as the `pl_augment`
/// expression shim.
///
/// Input contract: `inputs[0]` = y, `inputs[1]` = weights (nullable; a
/// length-1 null unless `model == "wls"`, where it is full-length prior
/// weights), `inputs[2..]` = x columns (at least one).
pub fn augment_fit(inputs: &[Series], kwargs: &AugmentKwargs) -> PolarsResult<Series> {
    if inputs.len() < 3 {
        return Err(
            polars_err!(ComputeError: "augment: expected y, weights, and at least one x column"),
        );
    }
    let n_rows = inputs[0].len();
    let n_features = inputs.len() - 2;

    let residual_type = match &kwargs.residual_type {
        Some(s) => {
            Some(parse_residual_type(s).map_err(|e| polars_err!(ComputeError: "augment: {}", e))?)
        }
        None => None,
    };

    let model = kwargs.model.to_lowercase();
    let needs_weights = model == "wls";

    let y_ca = super::inputs::as_f64(&inputs[0])?;

    // Hoisted once, before the validity scan: one cast per x column, reused
    // by both the scan below and the `Mat::from_fn` build further down.
    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[2 + col]))
        .collect::<PolarsResult<Vec<_>>>()?;

    let mut valid = vec![true; n_rows];
    for (i, ok) in valid.iter_mut().enumerate() {
        match y_ca.get(i) {
            Some(v) if v.is_finite() => {}
            _ => *ok = false,
        }
    }
    for ca in &x_cols {
        for (i, ok) in valid.iter_mut().enumerate() {
            match ca.get(i) {
                Some(v) if v.is_finite() => {}
                _ => *ok = false,
            }
        }
    }
    if needs_weights {
        let w_ca = super::inputs::as_f64(&inputs[1])?;
        if w_ca.len() != n_rows {
            return Err(
                polars_err!(ComputeError: "augment: model 'wls' requires a weights column"),
            );
        }
        for (i, ok) in valid.iter_mut().enumerate() {
            match w_ca.get(i) {
                Some(v) if v.is_finite() && v >= 0.0 => {}
                _ => *ok = false,
            }
        }
    }

    let valid_indices: Vec<usize> = (0..n_rows).filter(|&i| valid[i]).collect();
    let n_valid = valid_indices.len();
    if n_valid == 0 || n_features == 0 {
        return augment_nan_output(n_rows);
    }

    // Invariant relied on below: every index in `valid_indices` was proven, in
    // the validity scan above, to have a `Some(v)` with `v.is_finite()` in
    // every `x` column (and in `y`, and in `weights` when `needs_weights`) —
    // that is exactly how `valid`/`valid_indices` were constructed. So
    // `x_cols[..].get(valid_indices[..])` cannot return `None` for these rows
    // today. Still, follow `build_xy_data`'s convention (a few hundred lines
    // above) of falling back to `f64::NAN` rather than `.unwrap()`-panicking,
    // so a future refactor that reorders or short-circuits the validity scan
    // degrades to NaN output instead of a reachable panic on user input.
    let x = Mat::from_fn(n_valid, n_features, |row, col| {
        x_cols[col].get(valid_indices[row]).unwrap_or(f64::NAN)
    });
    let y = Col::from_fn(n_valid, |i| y_ca.get(valid_indices[i]).unwrap_or(f64::NAN));
    let weights: Option<Col<f64>> = if needs_weights {
        let w_ca = super::inputs::as_f64(&inputs[1])?;
        Some(Col::from_fn(n_valid, |i| {
            w_ca.get(valid_indices[i]).unwrap_or(f64::NAN)
        }))
    } else {
        None
    };

    let with_intercept = kwargs.with_intercept;

    macro_rules! run_augment {
        ($fit_result:expr) => {{
            let fitted = match $fit_result {
                Ok(f) => f,
                Err(_) => return augment_nan_output(n_rows),
            };
            let aug = match residual_type {
                Some(rt) => augment_with(&fitted, &x, &y, weights.as_ref(), rt),
                None => augment(&fitted, &x, &y, weights.as_ref()),
            };
            match aug {
                Ok(a) => augment_output(n_rows, &valid_indices, Some(&a)),
                Err(_) => augment_nan_output(n_rows),
            }
        }};
    }

    match model.as_str() {
        "ols" => {
            let m = OlsRegressor::builder()
                .with_intercept(with_intercept)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "wls" => {
            let w = weights.clone().ok_or_else(
                || polars_err!(ComputeError: "augment: model 'wls' requires weights"),
            )?;
            let m = WlsRegressor::builder()
                .with_intercept(with_intercept)
                .weights(w)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "logistic" => {
            let m = BinomialRegressor::logistic()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "probit" => {
            let m = BinomialRegressor::probit()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "cloglog" => {
            let m = BinomialRegressor::cloglog()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "poisson" => {
            let m = PoissonRegressor::log()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        "negative_binomial" => {
            let mut b = NegativeBinomialRegressor::builder()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol);
            b = match kwargs.theta {
                Some(t) => b.theta(t).estimate_theta(false),
                None => b.estimate_theta(true),
            };
            let m = b.build();
            run_augment!(m.fit(&x, &y))
        }
        "tweedie" => {
            // `link_power=None` (the default) leaves
            // `TweedieRegressorBuilder`'s own canonical-link default (`1 -
            // var_power`) untouched, exactly like `ps.tweedie()` and
            // `Tweedie(link_power=None)` — so augment describes the same
            // model the user fits with the same arguments. Passing an
            // explicit `link_power` (e.g. `0.0` for the log link, matching R's
            // `statmod::tweedie()` default and `GammaRegressor`'s convention)
            // overrides it, same as `py_tweedie.rs`.
            let mut builder = TweedieRegressor::builder()
                .var_power(kwargs.var_power)
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol);
            if let Some(lp) = kwargs.link_power {
                builder = builder.link_power(lp);
            }
            let m = builder.build();
            run_augment!(m.fit(&x, &y))
        }
        "gamma" => {
            let m = GammaRegressor::builder()
                .with_intercept(with_intercept)
                .max_iterations(kwargs.max_iter)
                .tolerance(kwargs.tol)
                .build();
            run_augment!(m.fit(&x, &y))
        }
        other => {
            Err(polars_err!(ComputeError: "augment: unknown or unsupported model '{}'", other))
        }
    }
}

/// Per-observation regression diagnostics (R `broom::augment`), one combined
/// row-aligned expression for every `Augmentable` model.
/// inputs[0] = y, inputs[1] = weights (nullable), inputs[2..] = x columns.
/// kwargs: model / residual_type / with_intercept / theta / var_power / link_power / max_iter / tol
/// — see [`AugmentKwargs`].
#[cfg(feature = "python")]
#[polars_expr(output_type_func=augment_output_dtype)]
fn pl_augment(inputs: &[Series], kwargs: AugmentKwargs) -> PolarsResult<Series> {
    augment_fit(inputs, &kwargs)
}

// ============================================================================
// ALM Expression
// ============================================================================

/// Parse distribution string to AlmDistribution enum. Mirrors `PyALM::parse_distribution`
/// to keep the expression and class APIs in lockstep — all 25 variants supported.
fn parse_alm_distribution(s: &str) -> Option<AlmDistribution> {
    match s.to_lowercase().as_str() {
        "normal" | "gaussian" => Some(AlmDistribution::Normal),
        "laplace" => Some(AlmDistribution::Laplace),
        "student_t" | "studentt" | "t" => Some(AlmDistribution::StudentT),
        "logistic" => Some(AlmDistribution::Logistic),
        "asymmetric_laplace" | "asymmetriclaplace" => Some(AlmDistribution::AsymmetricLaplace),
        "generalised_normal" | "generalisednormal" | "generalized_normal" => {
            Some(AlmDistribution::GeneralisedNormal)
        }
        "s" => Some(AlmDistribution::S),
        "lognormal" | "log_normal" => Some(AlmDistribution::LogNormal),
        "loglaplace" | "log_laplace" => Some(AlmDistribution::LogLaplace),
        "logs" | "log_s" => Some(AlmDistribution::LogS),
        "loggeneralisednormal" | "log_generalised_normal" => {
            Some(AlmDistribution::LogGeneralisedNormal)
        }
        "gamma" => Some(AlmDistribution::Gamma),
        "inverse_gaussian" | "inversegaussian" => Some(AlmDistribution::InverseGaussian),
        "exponential" => Some(AlmDistribution::Exponential),
        "folded_normal" | "foldednormal" => Some(AlmDistribution::FoldedNormal),
        "rectified_normal" | "rectifiednormal" => Some(AlmDistribution::RectifiedNormal),
        "beta" => Some(AlmDistribution::Beta),
        "logit_normal" | "logitnormal" => Some(AlmDistribution::LogitNormal),
        "poisson" => Some(AlmDistribution::Poisson),
        "negative_binomial" | "negativebinomial" | "negbin" => {
            Some(AlmDistribution::NegativeBinomial)
        }
        "binomial" => Some(AlmDistribution::Binomial),
        "geometric" => Some(AlmDistribution::Geometric),
        "cumulative_logistic" | "cumulativelogistic" | "ordinal_logistic" => {
            Some(AlmDistribution::CumulativeLogistic)
        }
        "cumulative_normal" | "cumulativenormal" | "ordinal_probit" => {
            Some(AlmDistribution::CumulativeNormal)
        }
        "boxcox_normal" | "boxcoxnormal" | "box_cox" => Some(AlmDistribution::BoxCoxNormal),
        _ => None,
    }
}

/// Parse link function string to LinkFunction enum. Mirrors `PyALM::parse_link`.
fn parse_alm_link(s: &str) -> Option<LinkFunction> {
    match s.to_lowercase().as_str() {
        "identity" => Some(LinkFunction::Identity),
        "log" => Some(LinkFunction::Log),
        "logit" => Some(LinkFunction::Logit),
        "probit" => Some(LinkFunction::Probit),
        "inverse" => Some(LinkFunction::Inverse),
        "sqrt" => Some(LinkFunction::Sqrt),
        "cloglog" | "complementary_log_log" => Some(LinkFunction::Cloglog),
        _ => None,
    }
}

/// Parse loss string to AlmLoss enum. Mirrors `PyALM::parse_loss`.
fn parse_alm_loss(s: &str, role_trim: Option<f64>) -> Option<AlmLoss> {
    match s.to_lowercase().as_str() {
        "likelihood" | "mle" => Some(AlmLoss::Likelihood),
        "mse" => Some(AlmLoss::MSE),
        "mae" => Some(AlmLoss::MAE),
        "ham" => Some(AlmLoss::HAM),
        "role" => Some(AlmLoss::ROLE {
            trim: role_trim.unwrap_or(0.05),
        }),
        _ => None,
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_alm` expression shim.
///
/// Input contract: `[y, distribution (str), link (str|null), loss (str), role_trim (f64|null),
///                   extra_parameter (f64|null), with_intercept (bool), x_0, ...]`.
pub fn alm_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let dist_str = inputs[1].str()?.get(0).unwrap_or("normal");
    let link_str = inputs[2].str()?.get(0);
    let loss_str = inputs[3].str()?.get(0).unwrap_or("likelihood");
    let role_trim = super::inputs::as_f64(&inputs[4])?.get(0);
    let extra_parameter = super::inputs::as_f64(&inputs[5])?.get(0);
    let with_intercept = inputs[6].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 7) {
        Ok(data) => data,
        Err(_) => return glm_nan_output(),
    };

    let distribution = match parse_alm_distribution(dist_str) {
        Some(d) => d,
        None => return glm_nan_output(),
    };
    let loss = match parse_alm_loss(loss_str, role_trim) {
        Some(l) => l,
        None => return glm_nan_output(),
    };

    let mut builder = AlmRegressor::builder()
        .distribution(distribution)
        .loss(loss)
        .with_intercept(with_intercept);

    if let Some(link_s) = link_str {
        match parse_alm_link(link_s) {
            Some(link) => builder = builder.link(link),
            None => return glm_nan_output(),
        }
    }
    if let Some(extra) = extra_parameter {
        builder = builder.extra_parameter(extra);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            glm_output(
                fitted.intercept(),
                &col_to_vec(fitted.coefficients()),
                result.aic,
                result.bic,
                result.n_observations,
            )
        }
        Err(_) => glm_nan_output(),
    }
}

/// ALM (Augmented Linear Model) expression.
/// inputs[0] = y, inputs[1] = distribution (str), inputs[2] = link (str|null),
/// inputs[3] = loss (str), inputs[4] = role_trim (f64|null), inputs[5] = extra_parameter (f64|null),
/// inputs[6] = with_intercept (bool), inputs[7..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=glm_output_dtype)]
fn pl_alm(inputs: &[Series]) -> PolarsResult<Series> {
    alm_fit(inputs)
}

// ============================================================================
// Summary Expressions (Tidy Coefficient Output)
// ============================================================================

/// Helper to build term names for coefficients
pub(crate) fn build_term_names(n_features: usize, with_intercept: bool) -> Vec<String> {
    let mut terms = Vec::with_capacity(n_features + if with_intercept { 1 } else { 0 });
    if with_intercept {
        terms.push("intercept".to_string());
    }
    for i in 1..=n_features {
        terms.push(format!("x{}", i));
    }
    terms
}

/// Public Rust-callable variant. Same input contract as the `pl_ols_summary` expression shim.
pub fn ols_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    ols_summary_fit_with(inputs, &LinearAliasKwargs::default())
}

/// Additive variant of [`ols_summary_fit`] taking the named `alias_tolerance`
/// option. Same positional input contract.
pub fn ols_summary_fit_with(inputs: &[Series], kwargs: &LinearAliasKwargs) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[2].str()?.get(0));
    let hc_type = parse_hc_type(inputs[3].str()?.get(0));
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = OlsRegressor::builder()
        .with_intercept(with_intercept)
        .compute_inference(true)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let terms = build_term_names(n_features, with_intercept);

            // Build coefficient vectors including intercept
            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            // If HC type is specified, use robust inference
            if let Some(hc) = hc_type {
                if let Ok(hc_inf) = fitted.hc_inference(&x, hc) {
                    if with_intercept {
                        estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                        if let Some(ref int_hc) = hc_inf.intercept {
                            std_errors.push(int_hc.std_error);
                            statistics.push(int_hc.t_statistic);
                            p_values.push(int_hc.p_value);
                        } else {
                            std_errors.push(f64::NAN);
                            statistics.push(f64::NAN);
                            p_values.push(f64::NAN);
                        }
                    }

                    let coefs = col_to_vec(fitted.coefficients());
                    estimates.extend(coefs);
                    std_errors.extend(col_to_vec(&hc_inf.std_errors));
                    statistics.extend(col_to_vec(&hc_inf.t_statistics));
                    p_values.extend(col_to_vec(&hc_inf.p_values));

                    return summary_output(terms, estimates, std_errors, statistics, p_values);
                }
                // Fall through to homoskedastic if HC computation fails
            }

            // Default homoskedastic path
            let result = fitted.result();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            // Add feature coefficients
            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// OLS summary expression - returns tidy coefficient table
/// inputs[0] = y, inputs[1] = with_intercept (bool), inputs[2] = solve_method (string or null),
/// inputs[3] = hc_type (string or null), inputs[4..] = x columns
/// kwargs: `alias_tolerance` (named, additive — see [`LinearAliasKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_ols_summary(inputs: &[Series], kwargs: LinearAliasKwargs) -> PolarsResult<Series> {
    ols_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_ridge_summary` expression shim.
pub fn ridge_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    ridge_summary_fit_with(inputs, &PenaltyKwargs::default())
}

/// Additive variant of [`ridge_summary_fit`] taking the named
/// [`PenaltyKwargs`] (`lambda_scaling`). Same positional input contract.
pub fn ridge_summary_fit_with(inputs: &[Series], kwargs: &PenaltyKwargs) -> PolarsResult<Series> {
    let scaling = parse_lambda_scaling(kwargs.lambda_scaling.as_deref())?;
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[3].str()?.get(0));
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = RidgeRegressor::builder()
        .lambda(lambda)
        .with_intercept(with_intercept)
        .lambda_scaling(scaling);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Ridge summary expression
/// inputs[0] = y, inputs[1] = lambda, inputs[2] = with_intercept, inputs[3] = solve_method (string or null), inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_ridge_summary(inputs: &[Series], kwargs: PenaltyKwargs) -> PolarsResult<Series> {
    ridge_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_elastic_net_summary` expression shim.
pub fn elastic_net_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    elastic_net_summary_fit_with(inputs, &PenaltyKwargs::default())
}

/// Additive variant of [`elastic_net_summary_fit`] taking the named
/// [`PenaltyKwargs`]. Same positional input contract.
pub fn elastic_net_summary_fit_with(
    inputs: &[Series],
    kwargs: &PenaltyKwargs,
) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.0);
    let alpha = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 4;

    let model = elastic_net_builder(
        lambda,
        alpha,
        with_intercept,
        kwargs.lambda_scaling.as_deref(),
        kwargs.max_iter,
        kwargs.tol,
    )?;
    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Elastic Net summary expression
/// inputs[0] = y, inputs[1] = lambda, inputs[2] = alpha, inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_elastic_net_summary(inputs: &[Series], kwargs: PenaltyKwargs) -> PolarsResult<Series> {
    elastic_net_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_wls_summary` expression shim.
pub fn wls_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    wls_summary_fit_with(inputs, &LinearAliasKwargs::default())
}

/// Additive variant of [`wls_summary_fit`] taking the named `alias_tolerance`
/// option. Same positional input contract.
pub fn wls_summary_fit_with(inputs: &[Series], kwargs: &LinearAliasKwargs) -> PolarsResult<Series> {
    let weights_series = super::inputs::as_f64(&inputs[1])?;
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[3].str()?.get(0));
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let weights_vec: Vec<f64> = weights_series.into_no_null_iter().collect();
    let weights = Col::from_fn(weights_vec.len(), |i| weights_vec[i]);

    let mut builder = WlsRegressor::builder()
        .with_intercept(with_intercept)
        .weights(weights)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// WLS summary expression
/// inputs[0] = y, inputs[1] = weights, inputs[2] = with_intercept, inputs[3] = solve_method (string or null), inputs[4..] = x columns
/// kwargs: `alias_tolerance` (named, additive — see [`LinearAliasKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_wls_summary(inputs: &[Series], kwargs: LinearAliasKwargs) -> PolarsResult<Series> {
    wls_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_rls_summary` expression shim.
pub fn rls_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    rls_summary_fit_with(inputs, &RlsKwargs::default())
}

/// Additive variant of [`rls_summary_fit`] taking the named
/// `initial_p_diagonal` option. Same positional input contract.
pub fn rls_summary_fit_with(inputs: &[Series], kwargs: &RlsKwargs) -> PolarsResult<Series> {
    let forgetting_factor = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.99);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let model = RlsRegressor::builder()
        .forgetting_factor(forgetting_factor)
        .with_intercept(with_intercept)
        .initial_p_diagonal(kwargs.initial_p_diagonal)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// RLS summary expression
/// inputs[0] = y, inputs[1] = forgetting_factor, inputs[2] = with_intercept, inputs[3..] = x columns
/// kwargs: `initial_p_diagonal` (named, additive — see [`RlsKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_rls_summary(inputs: &[Series], kwargs: RlsKwargs) -> PolarsResult<Series> {
    rls_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_bls_summary` expression shim.
pub fn bls_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lower_bound = super::inputs::as_f64(&inputs[1])?.get(0);
    let upper_bound = super::inputs::as_f64(&inputs[2])?.get(0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = BlsRegressor::builder().with_intercept(with_intercept);

    if let Some(lb) = lower_bound {
        builder = builder.lower_bound_all(lb);
    }
    if let Some(ub) = upper_bound {
        builder = builder.upper_bound_all(ub);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref ts) = result.t_statistics {
                statistics.extend(col_to_vec(ts));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// BLS summary expression
/// inputs[0] = y, inputs[1] = lower_bound, inputs[2] = upper_bound, inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_bls_summary(inputs: &[Series]) -> PolarsResult<Series> {
    bls_summary_fit(inputs)
}

// ============================================================================
// GLM Summary Expressions
// ============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_logistic_summary` expression shim.
pub fn logistic_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = BinomialRegressor::logistic().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Logistic summary expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_logistic_summary(inputs: &[Series]) -> PolarsResult<Series> {
    logistic_summary_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_poisson_summary` expression shim.
pub fn poisson_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = PoissonRegressor::builder().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Poisson summary expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_poisson_summary(inputs: &[Series]) -> PolarsResult<Series> {
    poisson_summary_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_negative_binomial_summary` expression shim.
pub fn negative_binomial_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    negative_binomial_summary_fit_with(inputs, &NegativeBinomialKwargs::default())
}

/// Additive variant of [`negative_binomial_summary_fit`] taking the named
/// `estimate_dispersion` option. Same positional input contract.
pub fn negative_binomial_summary_fit_with(
    inputs: &[Series],
    kwargs: &NegativeBinomialKwargs,
) -> PolarsResult<Series> {
    let theta = super::inputs::as_f64(&inputs[1])?.get(0);
    let lambda = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = NegativeBinomialRegressor::builder()
        .with_intercept(with_intercept)
        .estimate_dispersion(kwargs.estimate_dispersion);

    if let Some(t) = theta {
        builder = builder.theta(t).estimate_theta(false);
    } else {
        builder = builder.estimate_theta(true);
    }

    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Negative Binomial summary expression
/// inputs[0] = y, inputs[1] = theta, inputs[2] = lambda (L2 regularization), inputs[3] = with_intercept, inputs[4..] = x columns
/// kwargs: `estimate_dispersion` (named, additive — see [`NegativeBinomialKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_negative_binomial_summary(
    inputs: &[Series],
    kwargs: NegativeBinomialKwargs,
) -> PolarsResult<Series> {
    negative_binomial_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tweedie_summary` expression shim.
pub fn tweedie_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    tweedie_summary_fit_with(inputs, &TweedieKwargs::default())
}

/// Additive variant of [`tweedie_summary_fit`] taking the named `link_power`
/// option. Same positional input contract.
pub fn tweedie_summary_fit_with(inputs: &[Series], kwargs: &TweedieKwargs) -> PolarsResult<Series> {
    let var_power = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(1.5);
    let lambda = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 4;

    let (x, y) = match build_xy_data(inputs, 0, 4) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = TweedieRegressor::builder()
        .var_power(var_power)
        .with_intercept(with_intercept);

    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    if let Some(q) = kwargs.link_power {
        builder = builder.link_power(q);
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Tweedie summary expression
/// inputs[0] = y, inputs[1] = var_power, inputs[2] = lambda (L2 regularization), inputs[3] = with_intercept, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_tweedie_summary(inputs: &[Series], kwargs: TweedieKwargs) -> PolarsResult<Series> {
    tweedie_summary_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_probit_summary` expression shim.
pub fn probit_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = BinomialRegressor::probit().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Probit summary expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_probit_summary(inputs: &[Series]) -> PolarsResult<Series> {
    probit_summary_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cloglog_summary` expression shim.
pub fn cloglog_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let mut builder = BinomialRegressor::cloglog().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// Cloglog summary expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_cloglog_summary(inputs: &[Series]) -> PolarsResult<Series> {
    cloglog_summary_fit(inputs)
}

// ============================================================================
// Prediction Expressions
// ============================================================================

/// Kwargs for prediction functions - contains the prefix for output column names
#[derive(Deserialize)]
pub struct PredictKwargs {
    /// Prefix for output column names (e.g., "ols", "ridge", or user-provided)
    pub prefix: String,
}

/// Output type for prediction with intervals - uses prefix from kwargs
#[cfg(feature = "python")]
pub(crate) fn predict_output_dtype_with_prefix(
    _input_fields: &[Field],
    kwargs: PredictKwargs,
) -> PolarsResult<Field> {
    let prefix = &kwargs.prefix;
    let fields = vec![
        Field::new(format!("{}_prediction", prefix).into(), DataType::Float64),
        Field::new(format!("{}_lower", prefix).into(), DataType::Float64),
        Field::new(format!("{}_upper", prefix).into(), DataType::Float64),
    ];
    Ok(Field::new(
        format!("{}_predictions", prefix).into(),
        DataType::Struct(fields),
    ))
}

/// Create prediction output with prefixed field names
pub(crate) fn prediction_output_with_prefix(
    predictions: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    prefix: &str,
) -> PolarsResult<Series> {
    let n = predictions.len();

    let pred_s = Series::new(format!("{}_prediction", prefix).into(), predictions);
    let lower_s = Series::new(format!("{}_lower", prefix).into(), lower);
    let upper_s = Series::new(format!("{}_upper", prefix).into(), upper);

    let struct_ca = StructChunked::from_series(
        format!("{}_predictions", prefix).into(),
        n,
        [&pred_s, &lower_s, &upper_s].into_iter(),
    )?;

    Ok(struct_ca.into_series())
}

/// Create empty prediction output with prefixed field names
pub(crate) fn prediction_nan_output_with_prefix(n: usize, prefix: &str) -> PolarsResult<Series> {
    prediction_output_with_prefix(
        vec![f64::NAN; n],
        vec![f64::NAN; n],
        vec![f64::NAN; n],
        prefix,
    )
}

/// Kwargs of the GLM predict shims with the `se` option: output-column
/// `prefix` plus `se` (append a `{prefix}_se` field; default `false`).
#[derive(Deserialize, Clone, Debug)]
pub struct PredictSeKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// Append the standard error of the predicted mean as `{prefix}_se`.
    #[serde(default)]
    pub se: bool,
}

/// Kwargs of the OLS/WLS predict shims with the `se` option: as
/// [`LinearAliasPredictKwargs`] plus `se` (default `false`).
#[derive(Deserialize, Clone, Debug)]
pub struct LinearPredictSeKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// See [`LinearAliasKwargs::alias_tolerance`].
    #[serde(default = "default_alias_tolerance")]
    pub alias_tolerance: f64,
    /// Append the standard error of the fitted mean as `{prefix}_se`.
    #[serde(default)]
    pub se: bool,
}

/// Prediction struct fields, plus a trailing `{prefix}_se` when `se`.
#[cfg(feature = "python")]
fn predict_se_fields(prefix: &str, se: bool) -> Vec<Field> {
    let mut fields = vec![
        Field::new(format!("{}_prediction", prefix).into(), DataType::Float64),
        Field::new(format!("{}_lower", prefix).into(), DataType::Float64),
        Field::new(format!("{}_upper", prefix).into(), DataType::Float64),
    ];
    if se {
        fields.push(Field::new(
            format!("{}_se", prefix).into(),
            DataType::Float64,
        ));
    }
    fields
}

/// Output dtype of the GLM predict shims (`PredictSeKwargs`).
#[cfg(feature = "python")]
pub(crate) fn predict_se_output_dtype(
    _input_fields: &[Field],
    kwargs: PredictSeKwargs,
) -> PolarsResult<Field> {
    Ok(Field::new(
        format!("{}_predictions", kwargs.prefix).into(),
        DataType::Struct(predict_se_fields(&kwargs.prefix, kwargs.se)),
    ))
}

/// Output dtype of the OLS/WLS predict shims (`LinearPredictSeKwargs`).
#[cfg(feature = "python")]
pub(crate) fn linear_predict_se_output_dtype(
    _input_fields: &[Field],
    kwargs: LinearPredictSeKwargs,
) -> PolarsResult<Field> {
    Ok(Field::new(
        format!("{}_predictions", kwargs.prefix).into(),
        DataType::Struct(predict_se_fields(&kwargs.prefix, kwargs.se)),
    ))
}

/// [`prediction_output_with_prefix`] with an optional trailing `{prefix}_se`.
pub(crate) fn prediction_output_with_prefix_se(
    predictions: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    se: Option<Vec<f64>>,
    prefix: &str,
) -> PolarsResult<Series> {
    let Some(se) = se else {
        return prediction_output_with_prefix(predictions, lower, upper, prefix);
    };
    let n = predictions.len();
    let pred_s = Series::new(format!("{}_prediction", prefix).into(), predictions);
    let lower_s = Series::new(format!("{}_lower", prefix).into(), lower);
    let upper_s = Series::new(format!("{}_upper", prefix).into(), upper);
    let se_s = Series::new(format!("{}_se", prefix).into(), se);
    StructChunked::from_series(
        format!("{}_predictions", prefix).into(),
        n,
        [&pred_s, &lower_s, &upper_s, &se_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// All-NaN prediction output, with the `{prefix}_se` field when `se`.
pub(crate) fn prediction_nan_output_with_prefix_se(
    n: usize,
    prefix: &str,
    se: bool,
) -> PolarsResult<Series> {
    prediction_output_with_prefix_se(
        vec![f64::NAN; n],
        vec![f64::NAN; n],
        vec![f64::NAN; n],
        se.then(|| vec![f64::NAN; n]),
        prefix,
    )
}

/// Standard error of the predicted mean on the response scale for every row
/// of `x_pred` (`PredictWithSe`, confidence interval), masked to NaN for
/// rows excluded under the `"drop"` null policy. NaN everywhere when the fit
/// carries no covariance.
fn predict_se_column<F: PredictWithSe + ?Sized>(
    fitted: &F,
    x_pred: &Mat<f64>,
    valid_mask: &[bool],
    null_policy: &str,
) -> Vec<f64> {
    let n = x_pred.nrows();
    match fitted.predict_se(x_pred, &PredictSeOptions::new()) {
        Ok(r) => (0..n)
            .map(|i| {
                if null_policy == "drop" && !valid_mask[i] {
                    f64::NAN
                } else {
                    r.se_fit[i]
                }
            })
            .collect(),
        Err(_) => vec![f64::NAN; n],
    }
}

/// Build X matrix and y vector with null handling based on policy.
/// Returns (X, y, valid_mask) where valid_mask indicates which original rows were used.
pub(crate) fn build_xy_with_null_policy(
    inputs: &[Series],
    y_idx: usize,
    x_start_idx: usize,
    null_policy: &str,
) -> PolarsResult<XyNullPolicyResult> {
    let y_series = super::inputs::as_f64(&inputs[y_idx])?;
    let n_rows = y_series.len();
    let n_features = inputs.len() - x_start_idx;

    // Hoisted once for both policies below: one cast per x column, reused by
    // every null scan and `Mat::from_fn` build in this function.
    let x_cols: Vec<Float64Chunked> = (0..n_features)
        .map(|col| super::inputs::as_f64(&inputs[x_start_idx + col]))
        .collect::<PolarsResult<Vec<_>>>()?;

    match null_policy {
        "drop_y_zero_x" => {
            // Drop rows with null y, zero fill X
            let mut valid_mask = vec![true; n_rows];

            // Check y for nulls only
            for (i, mask) in valid_mask.iter_mut().enumerate() {
                if y_series.get(i).is_none() {
                    *mask = false;
                }
            }

            let valid_indices: Vec<usize> = valid_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| if v { Some(i) } else { None })
                .collect();

            let n_valid = valid_indices.len();

            if n_valid == 0 {
                return Err(polars_err!(ComputeError: "No valid rows after dropping null targets"));
            }

            // Build y for fitting (only valid rows)
            let y = Col::from_fn(n_valid, |i| y_series.get(valid_indices[i]).unwrap());

            // Build X for fitting (valid rows, zero fill nulls)
            let x_fit = Mat::from_fn(n_valid, n_features, |row, col| {
                x_cols[col].get(valid_indices[row]).unwrap_or(0.0)
            });

            // Build X for prediction (all rows, zero fill nulls)
            let x_pred = Mat::from_fn(n_rows, n_features, |row, col| {
                x_cols[col].get(row).unwrap_or(0.0)
            });

            Ok((x_fit, y, valid_mask, x_pred))
        }
        // Default: "drop" - drop rows with any nulls
        _ => {
            // Drop rows with any nulls - create mask of valid rows
            let mut valid_mask = vec![true; n_rows];

            // Check y for nulls
            for (i, mask) in valid_mask.iter_mut().enumerate() {
                if y_series.get(i).is_none() {
                    *mask = false;
                }
            }

            // Check X columns for nulls
            for col in &x_cols {
                for (i, mask) in valid_mask.iter_mut().enumerate() {
                    if col.get(i).is_none() {
                        *mask = false;
                    }
                }
            }

            let valid_indices: Vec<usize> = valid_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| if v { Some(i) } else { None })
                .collect();

            let n_valid = valid_indices.len();

            if n_valid == 0 {
                return Err(polars_err!(ComputeError: "No valid rows after dropping nulls"));
            }

            // Build y and X for fitting (only valid rows)
            let y = Col::from_fn(n_valid, |i| y_series.get(valid_indices[i]).unwrap());
            // `.unwrap()` is sound here: every column in `x_cols` was proven
            // convertible to Float64 by the hoisted cast above (a failed cast
            // would already have returned `Err` from this function), and the
            // null scan above covers every column in `x_cols`.
            let x_fit = Mat::from_fn(n_valid, n_features, |row, col| {
                x_cols[col].get(valid_indices[row]).unwrap()
            });

            // X for prediction - same as fitting data (predictions will be masked later)
            // But we need full X for prediction with NaN where nulls exist
            let x_pred = Mat::from_fn(n_rows, n_features, |row, col| {
                x_cols[col].get(row).unwrap_or(f64::NAN)
            });

            Ok((x_fit, y, valid_mask, x_pred))
        }
    }
}

/// Named kwargs for the OLS/WLS predict shims: output-column `prefix` plus
/// the `alias_tolerance` option.
#[derive(Deserialize, Clone, Debug)]
pub struct LinearAliasPredictKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// See [`LinearAliasKwargs::alias_tolerance`].
    #[serde(default = "default_alias_tolerance")]
    pub alias_tolerance: f64,
}

/// Public Rust-callable variant. Same input contract as the `pl_ols_predict` expression shim.
pub fn ols_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    ols_predict_fit_with(
        inputs,
        LinearAliasPredictKwargs {
            prefix: kwargs.prefix,
            alias_tolerance: LM_ALIAS_TOLERANCE,
        },
    )
}

/// Additive variant of [`ols_predict_fit`] taking the named `alias_tolerance`
/// option. Same positional input contract.
pub fn ols_predict_fit_with(
    inputs: &[Series],
    kwargs: LinearAliasPredictKwargs,
) -> PolarsResult<Series> {
    ols_predict_fit_se(
        inputs,
        LinearPredictSeKwargs {
            prefix: kwargs.prefix,
            alias_tolerance: kwargs.alias_tolerance,
            se: false,
        },
    )
}

/// Additive variant of [`ols_predict_fit_with`] taking the named `se`
/// option (append a `{prefix}_se` field: the standard error of the fitted
/// mean, R `predict.lm(se.fit = TRUE)`). Same positional input contract.
pub fn ols_predict_fit_se(
    inputs: &[Series],
    kwargs: LinearPredictSeKwargs,
) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[2].str()?.get(0));
    let interval = inputs[3].str()?.get(0); // None, "confidence", or "prediction"
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    // Get number of rows from the first series
    let n_rows = inputs[0].len();

    // Build data with null handling
    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = OlsRegressor::builder()
        .with_intercept(with_intercept)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            // Determine interval type
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            // Get predictions on full data (x_pred)
            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            // Apply mask for "drop" policy - set predictions to NaN where data was invalid
            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// OLS prediction expression - returns predictions with optional intervals.
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = solve_method (string or null),
/// inputs[3] = interval (string or null), inputs[4] = level, inputs[5] = null_policy, inputs[6..] = x columns
/// kwargs: `prefix`, `alias_tolerance`, `se` (named, additive — see [`LinearPredictSeKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=linear_predict_se_output_dtype)]
fn pl_ols_predict(inputs: &[Series], kwargs: LinearPredictSeKwargs) -> PolarsResult<Series> {
    ols_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_ridge_predict` expression shim.
pub fn ridge_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    ridge_predict_fit_with(inputs, &PredictOptionsKwargs::with_prefix(kwargs.prefix))
}

/// Additive variant of [`ridge_predict_fit`] taking [`PredictOptionsKwargs`]
/// (`lambda_scaling`). Same positional input contract.
pub fn ridge_predict_fit_with(
    inputs: &[Series],
    kwargs: &PredictOptionsKwargs,
) -> PolarsResult<Series> {
    let scaling = parse_lambda_scaling(kwargs.lambda_scaling.as_deref())?;
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[2].str()?.get(0));
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let lambda = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(1.0);
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let mut builder = RidgeRegressor::builder()
        .lambda(lambda)
        .with_intercept(with_intercept)
        .lambda_scaling(scaling);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Ridge prediction expression
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = solve_method (string or null),
/// inputs[3] = interval, inputs[4] = level, inputs[5] = null_policy, inputs[6] = lambda, inputs[7..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_options_output_dtype)]
fn pl_ridge_predict(inputs: &[Series], kwargs: PredictOptionsKwargs) -> PolarsResult<Series> {
    ridge_predict_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_elastic_net_predict` expression shim.
pub fn elastic_net_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    elastic_net_predict_fit_with(inputs, &PredictOptionsKwargs::with_prefix(kwargs.prefix))
}

/// Additive variant of [`elastic_net_predict_fit`] taking
/// [`PredictOptionsKwargs`] (`lambda_scaling`, `max_iter`, `tol`). Same
/// positional input contract.
pub fn elastic_net_predict_fit_with(
    inputs: &[Series],
    kwargs: &PredictOptionsKwargs,
) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let interval = inputs[2].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[4].str()?.get(0).unwrap_or("drop");
    let lambda = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(1.0);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.5);
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let model = elastic_net_builder(
        lambda,
        alpha,
        with_intercept,
        kwargs.lambda_scaling.as_deref(),
        kwargs.max_iter,
        kwargs.tol,
    )?;
    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Elastic Net prediction expression
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = interval, inputs[3] = level,
/// inputs[4] = null_policy, inputs[5] = lambda, inputs[6] = alpha, inputs[7..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_options_output_dtype)]
fn pl_elastic_net_predict(inputs: &[Series], kwargs: PredictOptionsKwargs) -> PolarsResult<Series> {
    elastic_net_predict_fit_with(inputs, &kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_wls_predict` expression shim.
pub fn wls_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    wls_predict_fit_with(
        inputs,
        LinearAliasPredictKwargs {
            prefix: kwargs.prefix,
            alias_tolerance: LM_ALIAS_TOLERANCE,
        },
    )
}

/// Additive variant of [`wls_predict_fit`] taking the named `alias_tolerance`
/// option. Same positional input contract.
pub fn wls_predict_fit_with(
    inputs: &[Series],
    kwargs: LinearAliasPredictKwargs,
) -> PolarsResult<Series> {
    wls_predict_fit_se(
        inputs,
        LinearPredictSeKwargs {
            prefix: kwargs.prefix,
            alias_tolerance: kwargs.alias_tolerance,
            se: false,
        },
    )
}

/// Additive variant of [`wls_predict_fit_with`] taking the named `se`
/// option (append a `{prefix}_se` field: the standard error of the fitted
/// mean, R `predict.lm(se.fit = TRUE)`). Same positional input contract.
pub fn wls_predict_fit_se(
    inputs: &[Series],
    kwargs: LinearPredictSeKwargs,
) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let solve_method = parse_solver_type(inputs[2].str()?.get(0));
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    // Build weights
    let weights_series = super::inputs::as_f64(&inputs[6])?;
    let weights = Col::from_fn(n_rows, |i| weights_series.get(i).unwrap_or(1.0));

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    // Build weights for fitting (only valid rows)
    let valid_indices: Vec<usize> = valid_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v { Some(i) } else { None })
        .collect();
    let weights_fit = Col::from_fn(valid_indices.len(), |i| weights[valid_indices[i]]);

    let mut builder = WlsRegressor::builder()
        .with_intercept(with_intercept)
        .weights(weights_fit)
        .alias_tolerance(kwargs.alias_tolerance);
    if let Some(solver) = solve_method {
        builder = builder.solve_method(solver);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// WLS prediction expression (weights column is inputs[7])
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = solve_method (string or null),
/// inputs[3] = interval, inputs[4] = level, inputs[5] = null_policy, inputs[6] = weights, inputs[7..] = x columns
/// kwargs: `prefix`, `alias_tolerance`, `se` (named, additive — see [`LinearPredictSeKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=linear_predict_se_output_dtype)]
fn pl_wls_predict(inputs: &[Series], kwargs: LinearPredictSeKwargs) -> PolarsResult<Series> {
    wls_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_rls_predict` expression shim.
pub fn rls_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    rls_predict_fit_with(
        inputs,
        RlsPredictKwargs {
            prefix: kwargs.prefix,
            initial_p_diagonal: default_initial_p_diagonal(),
        },
    )
}

/// Additive variant of [`rls_predict_fit`] taking the named
/// `initial_p_diagonal` option. Same positional input contract.
pub fn rls_predict_fit_with(inputs: &[Series], kwargs: RlsPredictKwargs) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let interval = inputs[2].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[4].str()?.get(0).unwrap_or("drop");
    let forgetting_factor = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.99);
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let model = RlsRegressor::builder()
        .forgetting_factor(forgetting_factor)
        .with_intercept(with_intercept)
        .initial_p_diagonal(kwargs.initial_p_diagonal)
        .build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Output dtype for `pl_rls_predict` — delegates to the shared prefix-based
/// prediction schema (`initial_p_diagonal` does not affect shape).
#[cfg(feature = "python")]
fn rls_predict_output_dtype(
    input_fields: &[Field],
    kwargs: RlsPredictKwargs,
) -> PolarsResult<Field> {
    predict_output_dtype_with_prefix(
        input_fields,
        PredictKwargs {
            prefix: kwargs.prefix,
        },
    )
}

/// RLS prediction expression
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = interval, inputs[3] = level,
/// inputs[4] = null_policy, inputs[5] = forgetting_factor, inputs[6..] = x columns
/// kwargs: `prefix`, `initial_p_diagonal` (named, additive — see [`RlsPredictKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=rls_predict_output_dtype)]
fn pl_rls_predict(inputs: &[Series], kwargs: RlsPredictKwargs) -> PolarsResult<Series> {
    rls_predict_fit_with(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_bls_predict` expression shim.
pub fn bls_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let interval = inputs[2].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[4].str()?.get(0).unwrap_or("drop");
    let lower_bound = super::inputs::as_f64(&inputs[5])?.get(0);
    let upper_bound = super::inputs::as_f64(&inputs[6])?.get(0);
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let mut builder = BlsRegressor::builder().with_intercept(with_intercept);
    if let Some(lb) = lower_bound {
        builder = builder.lower_bound_all(lb);
    }
    if let Some(ub) = upper_bound {
        builder = builder.upper_bound_all(ub);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// BLS prediction expression
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = interval, inputs[3] = level,
/// inputs[4] = null_policy, inputs[5] = lower_bound (or null), inputs[6] = upper_bound (or null),
/// inputs[7..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_output_dtype_with_prefix)]
fn pl_bls_predict(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    bls_predict_fit(inputs, kwargs)
}

/// Quantile prediction. Conditional quantile estimates; interval columns are NaN
/// unless [`quantile_predict_fit_with`] is given `interval = "confidence"`.
///
/// Input contract: `[y, tau (f64), with_intercept (bool), null_policy (str), x_0, ...]`.
pub fn quantile_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    quantile_predict_fit_with(inputs, &PredictOptionsKwargs::with_prefix(kwargs.prefix))
}

/// Additive variant of [`quantile_predict_fit`] taking
/// [`PredictOptionsKwargs`]: `alpha` (the L1 penalty) and, with
/// `interval = "confidence"`, `quantreg::predict.rq` confidence intervals at
/// `level` from the `se` (`"nid"` default, `"iid"`, `"boot"` with `n_boot` /
/// `seed`) coefficient covariance. Same positional input contract.
pub fn quantile_predict_fit_with(
    inputs: &[Series],
    kwargs: &PredictOptionsKwargs,
) -> PolarsResult<Series> {
    let alpha = kwargs.alpha.unwrap_or(0.0);
    check_quantile_alpha(alpha)?;
    let level = kwargs.level.unwrap_or(0.95);
    let se = match kwargs
        .interval
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("none") => None,
        Some("confidence") => {
            if !(level > 0.0 && level < 1.0) {
                return Err(polars_err!(
                    ComputeError: "quantile_predict: level must be in (0, 1), got {}",
                    level
                ));
            }
            quantile_se_kwarg(
                Some(kwargs.se.as_deref().unwrap_or("nid")),
                kwargs.n_boot,
                kwargs.seed,
                alpha,
            )?
        }
        Some(other) => {
            return Err(polars_err!(
                ComputeError: "quantile_predict: interval must be 'confidence' (quantreg predict.rq), got '{}'",
                other
            ))
        }
    };
    let tau = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.5);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let null_policy = inputs[3].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;
    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 4, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let model = QuantileRegressor::builder()
        .tau(tau)
        .with_intercept(with_intercept)
        .alpha(alpha)
        .build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let pred = fitted.predict(&x_pred);
            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred[i]
                    }
                })
                .collect();
            let mask = |v: &Col<f64>| -> Vec<f64> {
                (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            v[i]
                        }
                    })
                    .collect()
            };
            // Confidence intervals of `quantreg::predict.rq(interval =
            // "confidence", se = ...)` from the coefficient covariance;
            // NaN without `interval` or when inference fails.
            let ci = se.and_then(|se| {
                fitted
                    .inference(&x_fit, &y, se, level)
                    .and_then(|inf| inf.predict_interval(&x_pred, level))
                    .ok()
            });
            match ci {
                Some(p) => prediction_output_with_prefix(
                    predictions,
                    mask(&p.lower),
                    mask(&p.upper),
                    prefix,
                ),
                None => {
                    let nan = vec![f64::NAN; n_rows];
                    prediction_output_with_prefix(predictions, nan.clone(), nan, prefix)
                }
            }
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Quantile prediction expression.
/// inputs[0] = y, inputs[1] = tau, inputs[2] = with_intercept, inputs[3] = null_policy, inputs[4..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_options_output_dtype)]
fn pl_quantile_predict(inputs: &[Series], kwargs: PredictOptionsKwargs) -> PolarsResult<Series> {
    quantile_predict_fit_with(inputs, &kwargs)
}

/// Isotonic prediction. Uses the fitted step function on the single x column.
///
/// Input contract: `[y, x (f64), increasing (bool), null_policy (str)]`.
pub fn isotonic_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    let increasing = inputs[2].bool()?.get(0).unwrap_or(true);
    let _null_policy = inputs[3].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;
    let n_rows = inputs[0].len();

    let y_ca = super::inputs::as_f64(&inputs[0])?;
    let x_ca = super::inputs::as_f64(&inputs[1])?;

    let y_vec: Vec<f64> = y_ca.into_no_null_iter().collect();
    let x_vec: Vec<f64> = x_ca.into_no_null_iter().collect();
    if y_vec.len() != x_vec.len() || y_vec.is_empty() {
        return prediction_nan_output_with_prefix(n_rows, prefix);
    }
    let y_col = Col::from_fn(y_vec.len(), |i| y_vec[i]);
    let x_col = Col::from_fn(x_vec.len(), |i| x_vec[i]);

    let model = IsotonicRegressor::builder().increasing(increasing).build();

    match model.fit_1d(&x_col, &y_col) {
        Ok(fitted) => {
            let pred = fitted.predict_1d(&x_col);
            let mut predictions = vec![f64::NAN; n_rows];
            for (i, v) in (0..pred.nrows()).map(|i| (i, pred[i])).take(n_rows) {
                predictions[i] = v;
            }
            let nan = vec![f64::NAN; n_rows];
            prediction_output_with_prefix(predictions, nan.clone(), nan, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Isotonic prediction expression.
/// inputs[0] = y, inputs[1] = x (single feature), inputs[2] = increasing, inputs[3] = null_policy
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_output_dtype_with_prefix)]
fn pl_isotonic_predict(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    isotonic_predict_fit(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_logistic_predict` expression shim.
pub fn logistic_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    logistic_predict_fit_se(
        inputs,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: false,
        },
    )
}

/// Additive variant of [`logistic_predict_fit`] taking the named `se` option
/// (append a `{prefix}_se` field: the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`). Same positional input
/// contract.
pub fn logistic_predict_fit_se(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = BinomialRegressor::builder().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Logistic prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_se_output_dtype)]
fn pl_logistic_predict(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    logistic_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_poisson_predict` expression shim.
pub fn poisson_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    poisson_predict_fit_se(
        inputs,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: false,
        },
    )
}

/// Additive variant of [`poisson_predict_fit`] taking the named `se` option
/// (append a `{prefix}_se` field: the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`). Same positional input
/// contract.
pub fn poisson_predict_fit_se(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = PoissonRegressor::builder().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Poisson prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_se_output_dtype)]
fn pl_poisson_predict(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    poisson_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_negative_binomial_predict` expression shim.
pub fn negative_binomial_predict_fit(
    inputs: &[Series],
    kwargs: PredictKwargs,
) -> PolarsResult<Series> {
    negative_binomial_predict_fit_with(
        inputs,
        NegativeBinomialPredictKwargs {
            prefix: kwargs.prefix,
            estimate_dispersion: false,
        },
    )
}

/// Additive variant of [`negative_binomial_predict_fit`] taking the named
/// `estimate_dispersion` option (affects interval width, not the point prediction).
/// Same positional input contract.
pub fn negative_binomial_predict_fit_with(
    inputs: &[Series],
    kwargs: NegativeBinomialPredictKwargs,
) -> PolarsResult<Series> {
    negative_binomial_predict_fit_se(
        inputs,
        NegativeBinomialPredictSeKwargs {
            prefix: kwargs.prefix,
            estimate_dispersion: kwargs.estimate_dispersion,
            se: false,
        },
    )
}

/// Additive variant of [`negative_binomial_predict_fit_with`] taking the named
/// `se` option. Same positional input contract.
pub fn negative_binomial_predict_fit_se(
    inputs: &[Series],
    kwargs: NegativeBinomialPredictSeKwargs,
) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = NegativeBinomialRegressor::builder()
        .with_intercept(with_intercept)
        .estimate_dispersion(kwargs.estimate_dispersion);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Output dtype for `pl_negative_binomial_predict` — delegates to the shared
/// prefix-based prediction schema (`estimate_dispersion` does not affect shape).
#[cfg(feature = "python")]
fn negative_binomial_predict_output_dtype(
    input_fields: &[Field],
    kwargs: NegativeBinomialPredictSeKwargs,
) -> PolarsResult<Field> {
    predict_se_output_dtype(
        input_fields,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: kwargs.se,
        },
    )
}

/// Negative Binomial prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6..] = x columns
/// kwargs: `prefix`, `estimate_dispersion`, `se` (named, additive — see [`NegativeBinomialPredictSeKwargs`]).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=negative_binomial_predict_output_dtype)]
fn pl_negative_binomial_predict(
    inputs: &[Series],
    kwargs: NegativeBinomialPredictSeKwargs,
) -> PolarsResult<Series> {
    negative_binomial_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tweedie_predict` expression shim.
pub fn tweedie_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    tweedie_predict_fit_se(
        inputs,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: false,
        },
    )
}

/// Additive variant of [`tweedie_predict_fit`] taking the named `se` option
/// (append a `{prefix}_se` field: the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`). Same positional input
/// contract.
pub fn tweedie_predict_fit_se(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    tweedie_predict_fit_with(
        inputs,
        TweediePredictKwargs {
            prefix: kwargs.prefix,
            se: kwargs.se,
            link_power: None,
        },
    )
}

/// Kwargs of the Tweedie predict shim: [`PredictSeKwargs`] plus `link_power`.
#[derive(Deserialize, Clone, Debug)]
pub struct TweediePredictKwargs {
    /// Prefix for output column names.
    pub prefix: String,
    /// Append the standard error of the predicted mean as `{prefix}_se`.
    #[serde(default)]
    pub se: bool,
    /// See [`TweedieKwargs::link_power`].
    #[serde(default)]
    pub link_power: Option<f64>,
}

/// Additive variant of [`tweedie_predict_fit_se`] taking the named
/// `link_power` option. Same positional input contract.
pub fn tweedie_predict_fit_with(
    inputs: &[Series],
    kwargs: TweediePredictKwargs,
) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let var_power = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(1.5);
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = TweedieRegressor::builder()
        .var_power(var_power)
        .with_intercept(with_intercept);

    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    if let Some(q) = kwargs.link_power {
        builder = builder.link_power(q);
    }

    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Tweedie prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6] = var_power, inputs[7..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=tweedie_predict_output_dtype)]
fn pl_tweedie_predict(inputs: &[Series], kwargs: TweediePredictKwargs) -> PolarsResult<Series> {
    tweedie_predict_fit_with(inputs, kwargs)
}

/// Output dtype of `pl_tweedie_predict` (shape of [`predict_se_output_dtype`]).
#[cfg(feature = "python")]
fn tweedie_predict_output_dtype(
    input_fields: &[Field],
    kwargs: TweediePredictKwargs,
) -> PolarsResult<Field> {
    predict_se_output_dtype(
        input_fields,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: kwargs.se,
        },
    )
}

/// Public Rust-callable variant. Same input contract as the `pl_probit_predict` expression shim.
pub fn probit_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    probit_predict_fit_se(
        inputs,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: false,
        },
    )
}

/// Additive variant of [`probit_predict_fit`] taking the named `se` option
/// (append a `{prefix}_se` field: the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`). Same positional input
/// contract.
pub fn probit_predict_fit_se(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = BinomialRegressor::probit().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Probit prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_se_output_dtype)]
fn pl_probit_predict(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    probit_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cloglog_predict` expression shim.
pub fn cloglog_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    cloglog_predict_fit_se(
        inputs,
        PredictSeKwargs {
            prefix: kwargs.prefix,
            se: false,
        },
    )
}

/// Additive variant of [`cloglog_predict_fit`] taking the named `se` option
/// (append a `{prefix}_se` field: the standard error of the predicted mean,
/// R `predict.glm(se.fit = TRUE, type = "response")`). Same positional input
/// contract.
pub fn cloglog_predict_fit_se(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    let lambda = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let interval = inputs[3].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[5].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    };

    let mut builder = BinomialRegressor::cloglog().with_intercept(with_intercept);
    if lambda > 0.0 {
        builder = builder.lambda(lambda);
    }
    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            let se = kwargs
                .se
                .then(|| predict_se_column(&fitted, &x_pred, &valid_mask, null_policy));
            prediction_output_with_prefix_se(predictions, lower, upper, se, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix_se(n_rows, prefix, kwargs.se),
    }
}

/// Cloglog prediction expression
/// inputs[0] = y, inputs[1] = lambda (L2 regularization), inputs[2] = with_intercept, inputs[3] = interval, inputs[4] = level,
/// inputs[5] = null_policy, inputs[6..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_se_output_dtype)]
fn pl_cloglog_predict(inputs: &[Series], kwargs: PredictSeKwargs) -> PolarsResult<Series> {
    cloglog_predict_fit_se(inputs, kwargs)
}

/// Public Rust-callable variant. Same input contract as the `pl_alm_predict` expression shim.
pub fn alm_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    let with_intercept = inputs[1].bool()?.get(0).unwrap_or(true);
    let interval = inputs[2].str()?.get(0);
    let level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let null_policy = inputs[4].str()?.get(0).unwrap_or("drop");
    let dist_str = inputs[5].str()?.get(0).unwrap_or("normal");
    let prefix = &kwargs.prefix;

    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 6, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let distribution = match parse_alm_distribution(dist_str) {
        Some(d) => d,
        None => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let model = AlmRegressor::builder()
        .distribution(distribution)
        .with_intercept(with_intercept)
        .build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let interval_type = match interval {
                Some("confidence") => Some(IntervalType::Confidence),
                Some("prediction") => Some(IntervalType::Prediction),
                _ => None,
            };

            let pred_result = fitted.predict_with_interval(&x_pred, interval_type, level);

            let predictions: Vec<f64> = (0..n_rows)
                .map(|i| {
                    if null_policy == "drop" && !valid_mask[i] {
                        f64::NAN
                    } else {
                        pred_result.fit[i]
                    }
                })
                .collect();

            let (lower, upper) = if interval_type.is_some() {
                let lower: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.lower[i]
                        }
                    })
                    .collect();
                let upper: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        if null_policy == "drop" && !valid_mask[i] {
                            f64::NAN
                        } else {
                            pred_result.upper[i]
                        }
                    })
                    .collect();
                (lower, upper)
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };

            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// ALM prediction expression
/// inputs[0] = y, inputs[1] = with_intercept, inputs[2] = interval, inputs[3] = level,
/// inputs[4] = null_policy, inputs[5] = distribution, inputs[6..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_output_dtype_with_prefix)]
fn pl_alm_predict(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    alm_predict_fit(inputs, kwargs)
}

// ============================================================================
// GLM Summary Expressions
// ============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_alm_summary` expression shim.
pub fn alm_summary_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let dist_str = inputs[1].str()?.get(0).unwrap_or("normal");
    let with_intercept = inputs[2].bool()?.get(0).unwrap_or(true);
    let n_features = inputs.len() - 3;

    let (x, y) = match build_xy_data(inputs, 0, 3) {
        Ok(data) => data,
        Err(_) => return summary_nan_output(),
    };

    let distribution = match parse_alm_distribution(dist_str) {
        Some(d) => d,
        None => return summary_nan_output(),
    };

    let model = AlmRegressor::builder()
        .distribution(distribution)
        .with_intercept(with_intercept)
        .build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let terms = build_term_names(n_features, with_intercept);

            let mut estimates = Vec::new();
            let mut std_errors = Vec::new();
            let mut statistics = Vec::new();
            let mut p_values = Vec::new();

            if with_intercept {
                estimates.push(fitted.intercept().unwrap_or(f64::NAN));
                std_errors.push(result.intercept_std_error.unwrap_or(f64::NAN));
                statistics.push(result.intercept_t_statistic.unwrap_or(f64::NAN));
                p_values.push(result.intercept_p_value.unwrap_or(f64::NAN));
            }

            let coefs = col_to_vec(fitted.coefficients());
            estimates.extend(coefs);

            if let Some(ref se) = result.std_errors {
                std_errors.extend(col_to_vec(se));
            } else {
                std_errors.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref zs) = result.t_statistics {
                statistics.extend(col_to_vec(zs));
            } else {
                statistics.extend(vec![f64::NAN; n_features]);
            }

            if let Some(ref pv) = result.p_values {
                p_values.extend(col_to_vec(pv));
            } else {
                p_values.extend(vec![f64::NAN; n_features]);
            }

            summary_output(terms, estimates, std_errors, statistics, p_values)
        }
        Err(_) => summary_nan_output(),
    }
}

/// ALM summary expression
/// inputs[0] = y, inputs[1] = distribution, inputs[2] = with_intercept, inputs[3..] = x columns
#[cfg(feature = "python")]
#[polars_expr(output_type_func=summary_output_dtype)]
fn pl_alm_summary(inputs: &[Series]) -> PolarsResult<Series> {
    alm_summary_fit(inputs)
}

// ============================================================================
// AID (Automatic Identification of Demand) Expression
// ============================================================================

/// Output type for AID classification
#[cfg(feature = "python")]
fn aid_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("demand_type".into(), DataType::String),
        Field::new("is_intermittent".into(), DataType::Boolean),
        Field::new("is_fractional".into(), DataType::Boolean),
        Field::new("distribution".into(), DataType::String),
        Field::new("mean".into(), DataType::Float64),
        Field::new("variance".into(), DataType::Float64),
        Field::new("zero_proportion".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
        // Anomaly summary fields
        Field::new("has_stockouts".into(), DataType::Boolean),
        Field::new("is_new_product".into(), DataType::Boolean),
        Field::new("is_obsolete_product".into(), DataType::Boolean),
        Field::new("stockout_count".into(), DataType::UInt32),
        Field::new("new_product_count".into(), DataType::UInt32),
        Field::new("obsolete_product_count".into(), DataType::UInt32),
        Field::new("high_outlier_count".into(), DataType::UInt32),
        Field::new("low_outlier_count".into(), DataType::UInt32),
    ];
    Ok(Field::new("aid".into(), DataType::Struct(fields)))
}

/// Convert DemandType to string
fn demand_type_str(dt: DemandType) -> &'static str {
    match dt {
        DemandType::Regular => "regular",
        DemandType::Intermittent => "intermittent",
        _ => "unknown",
    }
}

/// Convert DemandDistribution to string
fn demand_distribution_str(dist: DemandDistribution) -> &'static str {
    match dist {
        DemandDistribution::Poisson => "poisson",
        DemandDistribution::NegativeBinomial => "negative_binomial",
        DemandDistribution::Geometric => "geometric",
        DemandDistribution::Normal => "normal",
        DemandDistribution::Gamma => "gamma",
        DemandDistribution::LogNormal => "lognormal",
        DemandDistribution::RectifiedNormal => "rectified_normal",
        _ => "unknown",
    }
}

/// Anomaly counts structure
struct AnomalyCounts {
    stockout: u32,
    new_product: u32,
    obsolete_product: u32,
    high_outlier: u32,
    low_outlier: u32,
}

impl AnomalyCounts {
    fn from_anomalies(anomalies: &[AnomalyType]) -> Self {
        let mut counts = AnomalyCounts {
            stockout: 0,
            new_product: 0,
            obsolete_product: 0,
            high_outlier: 0,
            low_outlier: 0,
        };
        for a in anomalies {
            match a {
                AnomalyType::Stockout => counts.stockout += 1,
                AnomalyType::NewProduct => counts.new_product += 1,
                AnomalyType::ObsoleteProduct => counts.obsolete_product += 1,
                AnomalyType::HighOutlier => counts.high_outlier += 1,
                AnomalyType::LowOutlier => counts.low_outlier += 1,
                _ => {}
            }
        }
        counts
    }

    fn has_stockouts(&self) -> bool {
        self.stockout > 0
    }

    fn is_new_product(&self) -> bool {
        self.new_product > 0
    }

    fn is_obsolete_product(&self) -> bool {
        self.obsolete_product > 0
    }
}

/// Create AID output struct
#[allow(clippy::too_many_arguments)]
fn aid_output(
    demand_type: &str,
    is_intermittent: bool,
    is_fractional: bool,
    distribution: &str,
    mean: f64,
    variance: f64,
    zero_proportion: f64,
    n_observations: u32,
    anomaly_counts: &AnomalyCounts,
) -> PolarsResult<Series> {
    let fields = vec![
        Series::new("demand_type".into(), vec![demand_type]),
        Series::new("is_intermittent".into(), vec![is_intermittent]),
        Series::new("is_fractional".into(), vec![is_fractional]),
        Series::new("distribution".into(), vec![distribution]),
        Series::new("mean".into(), vec![mean]),
        Series::new("variance".into(), vec![variance]),
        Series::new("zero_proportion".into(), vec![zero_proportion]),
        Series::new("n_observations".into(), vec![n_observations]),
        // Anomaly summary fields
        Series::new("has_stockouts".into(), vec![anomaly_counts.has_stockouts()]),
        Series::new(
            "is_new_product".into(),
            vec![anomaly_counts.is_new_product()],
        ),
        Series::new(
            "is_obsolete_product".into(),
            vec![anomaly_counts.is_obsolete_product()],
        ),
        Series::new("stockout_count".into(), vec![anomaly_counts.stockout]),
        Series::new("new_product_count".into(), vec![anomaly_counts.new_product]),
        Series::new(
            "obsolete_product_count".into(),
            vec![anomaly_counts.obsolete_product],
        ),
        Series::new(
            "high_outlier_count".into(),
            vec![anomaly_counts.high_outlier],
        ),
        Series::new("low_outlier_count".into(), vec![anomaly_counts.low_outlier]),
    ];

    StructChunked::from_series("aid".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Create AID NaN output
fn aid_nan_output() -> PolarsResult<Series> {
    let empty_counts = AnomalyCounts {
        stockout: 0,
        new_product: 0,
        obsolete_product: 0,
        high_outlier: 0,
        low_outlier: 0,
    };
    aid_output(
        "unknown",
        false,
        false,
        "unknown",
        f64::NAN,
        f64::NAN,
        f64::NAN,
        0,
        &empty_counts,
    )
}

/// Public Rust-callable variant. Same input contract as the `pl_aid` expression shim.
pub fn aid_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let intermittent_threshold = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.3);
    let detect_anomalies = inputs[2].bool()?.get(0).unwrap_or(true);

    let y_series = super::inputs::as_f64(&inputs[0])?;
    let n_rows = y_series.len();

    if n_rows == 0 {
        return aid_nan_output();
    }

    // Build y vector
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    let classifier = AidClassifier::builder()
        .intermittent_threshold(intermittent_threshold)
        .detect_anomalies(detect_anomalies)
        .build();

    let result = classifier.classify(&y);
    let anomaly_counts = AnomalyCounts::from_anomalies(&result.anomalies);

    aid_output(
        demand_type_str(result.demand_type),
        result.demand_type == DemandType::Intermittent,
        result.is_fractional,
        demand_distribution_str(result.distribution),
        result.parameters.mean,
        result.parameters.variance,
        result.zero_proportion,
        result.n_observations as u32,
        &anomaly_counts,
    )
}

/// Automatic Identification of Demand (AID) classifier.
///
/// Classifies demand patterns as regular or intermittent and selects the
/// best-fitting distribution.
///
/// # Arguments
/// * inputs[0] - y: demand time series
/// * inputs[1] - intermittent_threshold: threshold for classifying as intermittent (0.0 to 1.0)
/// * inputs[2] - detect_anomalies: whether to detect anomalies (boolean)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=aid_output_dtype)]
fn pl_aid(inputs: &[Series]) -> PolarsResult<Series> {
    aid_fit(inputs)
}

// ============================================================================
// AID Anomalies Expression
// ============================================================================

/// Output type for AID anomalies (per-observation)
#[cfg(feature = "python")]
fn aid_anomalies_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("stockout".into(), DataType::Boolean),
        Field::new("new_product".into(), DataType::Boolean),
        Field::new("obsolete_product".into(), DataType::Boolean),
        Field::new("high_outlier".into(), DataType::Boolean),
        Field::new("low_outlier".into(), DataType::Boolean),
    ];
    Ok(Field::new("aid_anomalies".into(), DataType::Struct(fields)))
}

/// Create AID anomalies output struct (per-row, not aggregated)
fn aid_anomalies_output(
    stockout: Vec<bool>,
    new_product: Vec<bool>,
    obsolete_product: Vec<bool>,
    high_outlier: Vec<bool>,
    low_outlier: Vec<bool>,
) -> PolarsResult<Series> {
    let n = stockout.len();

    let stockout_s = Series::new("stockout".into(), stockout);
    let new_product_s = Series::new("new_product".into(), new_product);
    let obsolete_product_s = Series::new("obsolete_product".into(), obsolete_product);
    let high_outlier_s = Series::new("high_outlier".into(), high_outlier);
    let low_outlier_s = Series::new("low_outlier".into(), low_outlier);

    let struct_ca = StructChunked::from_series(
        "aid_anomalies".into(),
        n,
        [
            &stockout_s,
            &new_product_s,
            &obsolete_product_s,
            &high_outlier_s,
            &low_outlier_s,
        ]
        .into_iter(),
    )?;

    Ok(struct_ca.into_series())
}

/// Create AID anomalies empty output
fn aid_anomalies_nan_output(n_rows: usize) -> PolarsResult<Series> {
    aid_anomalies_output(
        vec![false; n_rows],
        vec![false; n_rows],
        vec![false; n_rows],
        vec![false; n_rows],
        vec![false; n_rows],
    )
}

/// Public Rust-callable variant. Same input contract as the `pl_aid_anomalies` expression shim.
pub fn aid_anomalies_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let intermittent_threshold = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.3);

    let y_series = super::inputs::as_f64(&inputs[0])?;
    let n_rows = y_series.len();

    if n_rows == 0 {
        return aid_anomalies_nan_output(0);
    }

    // Build y vector
    let y_vec: Vec<f64> = y_series.into_no_null_iter().collect();
    let y = Col::from_fn(y_vec.len(), |i| y_vec[i]);

    let classifier = AidClassifier::builder()
        .intermittent_threshold(intermittent_threshold)
        .detect_anomalies(true)
        .build();

    let result = classifier.classify(&y);

    // Convert anomalies to per-type boolean vectors
    let mut stockout = vec![false; n_rows];
    let mut new_product = vec![false; n_rows];
    let mut obsolete_product = vec![false; n_rows];
    let mut high_outlier = vec![false; n_rows];
    let mut low_outlier = vec![false; n_rows];

    for (i, anomaly) in result.anomalies.iter().enumerate() {
        match anomaly {
            AnomalyType::Stockout => stockout[i] = true,
            AnomalyType::NewProduct => new_product[i] = true,
            AnomalyType::ObsoleteProduct => obsolete_product[i] = true,
            AnomalyType::HighOutlier => high_outlier[i] = true,
            AnomalyType::LowOutlier => low_outlier[i] = true,
            _ => {}
        }
    }

    aid_anomalies_output(
        stockout,
        new_product,
        obsolete_product,
        high_outlier,
        low_outlier,
    )
}

/// AID Anomalies expression - returns per-observation anomaly flags.
///
/// # Arguments
/// * inputs[0] - y: demand time series
/// * inputs[1] - intermittent_threshold: threshold for classifying as intermittent (0.0 to 1.0)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=aid_anomalies_output_dtype)]
fn pl_aid_anomalies(inputs: &[Series]) -> PolarsResult<Series> {
    aid_anomalies_fit(inputs)
}

// ============================================================================
// Dynamic Linear Model (LmDynamic) Expression
// ============================================================================

/// Parse information criterion string
fn parse_ic(s: &str) -> Option<InformationCriterion> {
    match s.to_lowercase().as_str() {
        "aic" => Some(InformationCriterion::AIC),
        "aicc" | "aic_c" => Some(InformationCriterion::AICc),
        "bic" => Some(InformationCriterion::BIC),
        _ => None,
    }
}

/// Output type for dynamic linear model
#[cfg(feature = "python")]
fn lm_dynamic_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("r_squared".into(), DataType::Float64),
        Field::new("adj_r_squared".into(), DataType::Float64),
        Field::new("mse".into(), DataType::Float64),
        Field::new("rmse".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
    ];
    Ok(Field::new("lm_dynamic".into(), DataType::Struct(fields)))
}

/// Create dynamic linear model output struct
fn lm_dynamic_output(
    intercept: Option<f64>,
    coefficients: &[f64],
    r_squared: f64,
    adj_r_squared: f64,
    mse: f64,
    rmse: f64,
    n_observations: u32,
) -> PolarsResult<Series> {
    let coef_series = Series::new("".into(), coefficients);

    let fields = [
        Series::new("intercept".into(), vec![intercept.unwrap_or(f64::NAN)]),
        Series::new("coefficients".into(), vec![coef_series]),
        Series::new("r_squared".into(), vec![r_squared]),
        Series::new("adj_r_squared".into(), vec![adj_r_squared]),
        Series::new("mse".into(), vec![mse]),
        Series::new("rmse".into(), vec![rmse]),
        Series::new("n_observations".into(), vec![n_observations]),
    ];

    StructChunked::from_series("lm_dynamic".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Create dynamic linear model NaN output
fn lm_dynamic_nan_output() -> PolarsResult<Series> {
    lm_dynamic_output(None, &[], f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0)
}

/// Public Rust-callable variant. Same input contract as the `pl_lm_dynamic` expression shim.
pub fn lm_dynamic_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let ic_str = inputs[1].str()?.get(0).unwrap_or("aicc");
    let dist_str = inputs[2].str()?.get(0).unwrap_or("normal");
    let lowess_span = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.3);
    let max_models = super::inputs::as_u32(&inputs[4])?.get(0).unwrap_or(4096) as usize;
    let with_intercept = inputs[5].bool()?.get(0).unwrap_or(true);

    let (x, y) = match build_xy_data(inputs, 0, 6) {
        Ok(data) => data,
        Err(_) => return lm_dynamic_nan_output(),
    };

    let ic_type = match parse_ic(ic_str) {
        Some(ic) => ic,
        None => return lm_dynamic_nan_output(),
    };

    let distribution = match parse_alm_distribution(dist_str) {
        Some(d) => d,
        None => return lm_dynamic_nan_output(),
    };

    let mut builder = LmDynamicRegressor::builder()
        .ic(ic_type)
        .distribution(distribution)
        .with_intercept(with_intercept)
        .max_models(max_models);

    if lowess_span > 0.0 {
        builder = builder.lowess_span(lowess_span);
    } else {
        builder = builder.no_smoothing();
    }

    let model = builder.build();

    match model.fit(&x, &y) {
        Ok(fitted) => {
            let result = fitted.result();
            let coefficients = col_to_vec(&result.coefficients);

            lm_dynamic_output(
                result.intercept,
                &coefficients,
                result.r_squared,
                result.adj_r_squared,
                result.mse,
                result.rmse,
                result.n_observations as u32,
            )
        }
        Err(_) => lm_dynamic_nan_output(),
    }
}

/// Dynamic Linear Model regression.
///
/// A time-varying parameter model that combines multiple candidate regression
/// models using pointwise information criteria weighting.
///
/// # Arguments
/// * inputs[0] - y: target variable
/// * inputs[1] - ic: information criterion ("aic", "aicc", "bic")
/// * inputs[2] - distribution: error distribution
/// * inputs[3] - lowess_span: LOWESS smoothing span (0.0 to disable, 0.05-1.0 to enable)
/// * inputs[4] - max_models: maximum number of candidate models
/// * inputs[5] - with_intercept: whether to include intercept
/// * inputs[6..] - x: feature variables
#[cfg(feature = "python")]
#[polars_expr(output_type_func=lm_dynamic_output_dtype)]
fn pl_lm_dynamic(inputs: &[Series]) -> PolarsResult<Series> {
    lm_dynamic_fit(inputs)
}

/// Dynamic Linear Model prediction using time-averaged coefficients.
///
/// Input contract: `[y, ic (str), distribution (str), lowess_span (f64),
///                   max_models (u32), with_intercept (bool), null_policy (str), x_0, ...]`.
/// Interval columns are NaN (no analytic intervals for the time-varying mixture).
pub fn lm_dynamic_predict_fit(inputs: &[Series], kwargs: PredictKwargs) -> PolarsResult<Series> {
    lm_dynamic_predict_fit_with(inputs, &PredictOptionsKwargs::with_prefix(kwargs.prefix))
}

/// Additive variant of [`lm_dynamic_predict_fit`] taking
/// [`PredictOptionsKwargs`]: `interval` (`"confidence"` / `"prediction"`)
/// and `level` fill `lower` / `upper` from anofox-regression
/// `FittedLmDynamic::predict_with_interval`. Same positional input contract.
pub fn lm_dynamic_predict_fit_with(
    inputs: &[Series],
    kwargs: &PredictOptionsKwargs,
) -> PolarsResult<Series> {
    let interval_type = match kwargs.interval.as_deref() {
        None => None,
        Some("confidence") => Some(IntervalType::Confidence),
        Some("prediction") => Some(IntervalType::Prediction),
        Some(other) => {
            return Err(polars_err!(
                ComputeError: "lm_dynamic_predict: interval must be None, 'confidence' or 'prediction' (got '{}')",
                other
            ))
        }
    };
    let level = kwargs.level.unwrap_or(0.95);
    let ic_str = inputs[1].str()?.get(0).unwrap_or("aicc");
    let dist_str = inputs[2].str()?.get(0).unwrap_or("normal");
    let lowess_span = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.3);
    let max_models = super::inputs::as_u32(&inputs[4])?.get(0).unwrap_or(4096) as usize;
    let with_intercept = inputs[5].bool()?.get(0).unwrap_or(true);
    let null_policy = inputs[6].str()?.get(0).unwrap_or("drop");
    let prefix = &kwargs.prefix;
    let n_rows = inputs[0].len();

    let (x_fit, y, valid_mask, x_pred) = match build_xy_with_null_policy(inputs, 0, 7, null_policy)
    {
        Ok(data) => data,
        Err(_) => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let ic_type = match parse_ic(ic_str) {
        Some(ic) => ic,
        None => return prediction_nan_output_with_prefix(n_rows, prefix),
    };
    let distribution = match parse_alm_distribution(dist_str) {
        Some(d) => d,
        None => return prediction_nan_output_with_prefix(n_rows, prefix),
    };

    let mut builder = LmDynamicRegressor::builder()
        .ic(ic_type)
        .distribution(distribution)
        .with_intercept(with_intercept)
        .max_models(max_models);
    if lowess_span > 0.0 {
        builder = builder.lowess_span(lowess_span);
    } else {
        builder = builder.no_smoothing();
    }

    let model = builder.build();

    match model.fit(&x_fit, &y) {
        Ok(fitted) => {
            let r = fitted.predict_with_interval(&x_pred, interval_type, level);
            let keep = |i: usize| !(null_policy == "drop" && !valid_mask[i]);
            let pick = |v: &Col<f64>| -> Vec<f64> {
                (0..n_rows)
                    .map(|i| if keep(i) { v[i] } else { f64::NAN })
                    .collect()
            };
            let predictions = pick(&r.fit);
            let (lower, upper) = if interval_type.is_some() {
                (pick(&r.lower), pick(&r.upper))
            } else {
                (vec![f64::NAN; n_rows], vec![f64::NAN; n_rows])
            };
            prediction_output_with_prefix(predictions, lower, upper, prefix)
        }
        Err(_) => prediction_nan_output_with_prefix(n_rows, prefix),
    }
}

/// Dynamic Linear Model prediction expression.
/// inputs[0] = y, inputs[1] = ic, inputs[2] = distribution, inputs[3] = lowess_span,
/// inputs[4] = max_models (u32), inputs[5] = with_intercept, inputs[6] = null_policy, inputs[7..] = x
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=predict_options_output_dtype)]
fn pl_lm_dynamic_predict(inputs: &[Series], kwargs: PredictOptionsKwargs) -> PolarsResult<Series> {
    lm_dynamic_predict_fit_with(inputs, &kwargs)
}
