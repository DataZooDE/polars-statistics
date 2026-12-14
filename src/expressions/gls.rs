//! Generalized least squares expressions (`ps.gls`, `ps.gls_summary`,
//! `ps.gls_predict`), backed by `anofox_regression::solvers::GlsRegressor`
//! (R's `nlme::gls`).
//!
//! The errors of one group (subject) are correlated, `Var(ε_g) = σ² A_g R_g
//! A_g`, with `R_g` from a correlation structure and the diagonal `A_g` from a
//! variance function; different groups are independent. `args` carry the
//! per-row data in the fixed order `[y, group, time?, variance_covariate?,
//! *x]`, where each optional column is present exactly when its `has_*` flag
//! is set.

use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use statrs::distribution::{ContinuousCDF, StudentsT};

use anofox_regression::solvers::{
    FittedGls, GlsCorrelation, GlsMethod, GlsRegressor, GlsVariance, IterativeFit,
};

use crate::expressions::cox::label_codes;
#[cfg(feature = "python")]
use crate::expressions::penalized_glm::inference_summary_output_dtype;
use crate::expressions::penalized_glm::{inference_summary_nan_output, inference_summary_output};
#[cfg(feature = "python")]
use crate::expressions::regression::{predict_output_dtype_with_prefix, PredictKwargs};
use crate::expressions::regression::{
    prediction_nan_output_with_prefix, prediction_output_with_prefix,
};

/// Named kwargs shared by every GLS expression.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct GlsKwargs {
    /// Correlation structure: `"independent"`, `"compound_symmetry"`,
    /// `"ar1"`, `"car1"`, `"exponential"`, `"gaussian"`, `"linear"`,
    /// `"spherical"` or `"unstructured"`.
    pub correlation: String,
    /// Estimate a nugget effect (spatial structures only).
    pub nugget: bool,
    /// Variance function: `"constant"`, `"ident"`, `"power"` or
    /// `"exponential"`.
    pub variance: String,
    /// `"reml"` (default) or `"ml"`.
    pub method: String,
    /// Prepend an intercept column.
    pub with_intercept: bool,
    /// Level of the coefficient, variance-parameter and prediction intervals.
    pub conf_level: f64,
    /// Maximum L-BFGS iterations for the variance–covariance parameters.
    pub max_iter: usize,
    /// A time column follows the group column.
    pub has_time: bool,
    /// A variance-covariate column follows (`ident` strata or the
    /// `power` / `exponential` covariate).
    pub has_variance_covariate: bool,
    /// Output prefix of `gls_predict`.
    pub prefix: String,
}

impl Default for GlsKwargs {
    fn default() -> Self {
        Self {
            correlation: "independent".to_string(),
            nugget: false,
            variance: "constant".to_string(),
            method: "reml".to_string(),
            with_intercept: true,
            conf_level: 0.95,
            max_iter: 500,
            has_time: false,
            has_variance_covariate: false,
            prefix: "gls".to_string(),
        }
    }
}

/// Parse a GLS correlation structure name (case-insensitive).
pub fn parse_gls_correlation(s: &str, nugget: bool) -> Result<GlsCorrelation, String> {
    let spatial_only = |c: GlsCorrelation| -> Result<GlsCorrelation, String> {
        if nugget {
            Err(format!(
                "nugget=True needs a spatial correlation (\"exponential\", \"gaussian\", \
                 \"linear\" or \"spherical\"), got \"{s}\""
            ))
        } else {
            Ok(c)
        }
    };
    match s.to_ascii_lowercase().as_str() {
        "independent" | "none" => spatial_only(GlsCorrelation::Independent),
        "compound_symmetry" | "cs" | "compsymm" => spatial_only(GlsCorrelation::CompoundSymmetry),
        "ar1" => spatial_only(GlsCorrelation::Ar1),
        "car1" | "continuous_ar1" => spatial_only(GlsCorrelation::ContinuousAr1),
        "unstructured" | "symm" => spatial_only(GlsCorrelation::Unstructured),
        "exponential" | "exp" => Ok(GlsCorrelation::Exponential { nugget }),
        "gaussian" | "gaus" => Ok(GlsCorrelation::Gaussian { nugget }),
        "linear" | "lin" => Ok(GlsCorrelation::Linear { nugget }),
        "spherical" | "spher" => Ok(GlsCorrelation::Spherical { nugget }),
        other => Err(format!(
            "unknown GLS correlation \"{other}\" (expected \"independent\", \
             \"compound_symmetry\", \"ar1\", \"car1\", \"exponential\", \"gaussian\", \
             \"linear\", \"spherical\" or \"unstructured\")"
        )),
    }
}

/// Parse a GLS estimation method (`"reml"` / `"ml"`).
pub fn parse_gls_method(s: &str) -> Result<GlsMethod, String> {
    match s.to_ascii_lowercase().as_str() {
        "reml" => Ok(GlsMethod::Reml),
        "ml" => Ok(GlsMethod::Ml),
        other => Err(format!(
            "unknown GLS method \"{other}\" (expected \"reml\" or \"ml\")"
        )),
    }
}

/// Validate a variance-function name; `true` when it needs a covariate.
pub fn check_gls_variance(s: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "constant" | "none" => Ok(false),
        "ident" | "power" | "exponential" | "exp" => Ok(true),
        other => Err(format!(
            "unknown GLS variance function \"{other}\" (expected \"constant\", \"ident\", \
             \"power\" or \"exponential\")"
        )),
    }
}

/// Build the variance function from its name and per-row covariate
/// (`ident`: integer stratum codes; `power` / `exponential`: the covariate).
pub fn gls_variance(
    name: &str,
    strata: Option<Vec<usize>>,
    covariate: Option<Vec<f64>>,
) -> Result<GlsVariance, String> {
    let need = |what: &str| format!("variance=\"{name}\" needs a {what}");
    match name.to_ascii_lowercase().as_str() {
        "constant" | "none" => Ok(GlsVariance::Constant),
        "ident" => Ok(GlsVariance::Ident(
            strata.ok_or_else(|| need("stratum column"))?,
        )),
        "power" => Ok(GlsVariance::Power(
            covariate.ok_or_else(|| need("covariate column"))?,
        )),
        "exponential" | "exp" => Ok(GlsVariance::Exponential(
            covariate.ok_or_else(|| need("covariate column"))?,
        )),
        other => Err(format!("unknown GLS variance function \"{other}\"")),
    }
}

/// Validate the scalar options and return a builder (variance function set
/// later).
pub fn gls_builder(
    correlation: &str,
    nugget: bool,
    method: &str,
    with_intercept: bool,
    conf_level: f64,
    max_iter: usize,
) -> Result<anofox_regression::solvers::GlsRegressorBuilder, String> {
    if !(conf_level > 0.0 && conf_level < 1.0) {
        return Err(format!("conf_level must be in (0, 1), got {conf_level}"));
    }
    if max_iter < 1 {
        return Err(format!("max_iter must be >= 1, got {max_iter}"));
    }
    Ok(GlsRegressor::builder()
        .correlation(parse_gls_correlation(correlation, nugget)?)
        .method(parse_gls_method(method)?)
        .with_intercept(with_intercept)
        .confidence_level(conf_level)
        .max_iterations(max_iter))
}

fn f64_values(s: &Series) -> Result<Vec<f64>, String> {
    let ca = super::inputs::as_f64(s).map_err(|e| e.to_string())?;
    Ok((0..ca.len())
        .map(|i| ca.get(i).unwrap_or(f64::NAN))
        .collect())
}

fn list_f64(name: &str, v: &[f64]) -> Series {
    Series::new(name.into(), &[Series::new("item".into(), v)])
}

/// Per-row GLS data, every column at full length.
struct GlsRows {
    y: Vec<f64>,
    group: Vec<Option<usize>>,
    time: Option<Vec<f64>>,
    strata: Option<Vec<Option<usize>>>,
    covariate: Option<Vec<f64>>,
    x: Vec<Vec<f64>>,
}

impl GlsRows {
    fn predictable(&self, i: usize) -> bool {
        self.x.iter().all(|c| c[i].is_finite())
    }

    fn usable(&self, i: usize) -> bool {
        self.predictable(i)
            && self.y[i].is_finite()
            && self.group[i].is_some()
            && self.time.as_ref().is_none_or(|t| t[i].is_finite())
            && self.strata.as_ref().is_none_or(|s| s[i].is_some())
            && self.covariate.as_ref().is_none_or(|c| c[i].is_finite())
    }
}

fn gls_rows(inputs: &[Series], kwargs: &GlsKwargs) -> Result<GlsRows, String> {
    let mut k = 2;
    let mut next = || {
        let s = &inputs[k];
        k += 1;
        s
    };
    let time = kwargs.has_time.then(|| f64_values(next())).transpose()?;
    let (strata, covariate) = if kwargs.has_variance_covariate {
        let s = next();
        if kwargs.variance.eq_ignore_ascii_case("ident") {
            (Some(label_codes(s)?), None)
        } else {
            (None, Some(f64_values(s)?))
        }
    } else {
        (None, None)
    };
    let x = inputs[k..]
        .iter()
        .map(f64_values)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GlsRows {
        y: f64_values(&inputs[0])?,
        group: label_codes(&inputs[1])?,
        time,
        strata,
        covariate,
        x,
    })
}

struct GlsFitted {
    fit: FittedGls,
    data: GlsRows,
    n_obs: usize,
    n_groups: usize,
}

fn validate_kwargs(kwargs: &GlsKwargs) -> PolarsResult<()> {
    gls_builder(
        &kwargs.correlation,
        kwargs.nugget,
        &kwargs.method,
        kwargs.with_intercept,
        kwargs.conf_level,
        kwargs.max_iter,
    )
    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let needs =
        check_gls_variance(&kwargs.variance).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    if needs != kwargs.has_variance_covariate {
        return Err(polars_err!(ComputeError:
            "variance=\"{}\" {} a variance_covariate column", kwargs.variance,
            if needs { "needs" } else { "takes no" }));
    }
    Ok(())
}

fn gls_from_inputs(inputs: &[Series], kwargs: &GlsKwargs) -> PolarsResult<Option<GlsFitted>> {
    validate_kwargs(kwargs)?;
    let Ok(data) = gls_rows(inputs, kwargs) else {
        return Ok(None);
    };
    let rows: Vec<usize> = (0..data.y.len()).filter(|&i| data.usable(i)).collect();
    let pick = |v: &Vec<f64>| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
    let strata = data
        .strata
        .as_ref()
        .map(|s| rows.iter().map(|&i| s[i].unwrap_or(0)).collect());
    let variance = match gls_variance(&kwargs.variance, strata, data.covariate.as_ref().map(pick)) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let reg = gls_builder(
        &kwargs.correlation,
        kwargs.nugget,
        &kwargs.method,
        kwargs.with_intercept,
        kwargs.conf_level,
        kwargs.max_iter,
    )
    .map_err(|e| polars_err!(ComputeError: "{}", e))?
    .variance(variance)
    .build();
    let x = Mat::from_fn(rows.len(), data.x.len(), |r, j| data.x[j][rows[r]]);
    let y = Col::from_fn(rows.len(), |r| data.y[rows[r]]);
    let group: Vec<usize> = rows.iter().map(|&i| data.group[i].unwrap_or(0)).collect();
    let time = data.time.as_ref().map(pick);
    let mut distinct = group.clone();
    distinct.sort_unstable();
    distinct.dedup();
    match reg.fit(&x, &y, &group, time.as_deref()) {
        Ok(fit) => Ok(Some(GlsFitted {
            fit,
            data,
            n_obs: rows.len(),
            n_groups: distinct.len(),
        })),
        Err(_) => Ok(None),
    }
}

const GLS_LISTS: &[&str] = &[
    "coefficients",
    "std_errors",
    "t_values",
    "p_values",
    "conf_interval_lower",
    "conf_interval_upper",
    "correlation_params",
    "correlation_params_lower",
    "correlation_params_upper",
    "variance_params",
    "variance_params_lower",
    "variance_params_upper",
];

const GLS_SCALARS: &[&str] = &[
    "sigma",
    "sigma_lower",
    "sigma_upper",
    "log_likelihood",
    "aic",
    "bic",
    "df_residual",
];

/// Output schema of `pl_gls`.
pub fn gls_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = GLS_LISTS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::List(Box::new(DataType::Float64))))
        .collect();
    fields.extend(
        GLS_SCALARS
            .iter()
            .map(|n| Field::new((*n).into(), DataType::Float64)),
    );
    for n in ["n_params", "n_observations", "n_groups", "iterations"] {
        fields.push(Field::new(n.into(), DataType::UInt32));
    }
    fields.push(Field::new("converged".into(), DataType::Boolean));
    Ok(Field::new("gls".into(), DataType::Struct(fields)))
}

/// `(lower, estimate, upper)` lists of the variance–covariance parameter
/// intervals (NaN limits when unavailable).
fn var_cov_limits(fit: &FittedGls) -> [[Vec<f64>; 2]; 2] {
    let n_cor = fit.correlation_params().nrows();
    let n_var = fit.variance_params().nrows();
    match fit.var_cov_intervals() {
        Some(iv) => [
            [
                iv.correlation.iter().map(|i| i.lower).collect(),
                iv.correlation.iter().map(|i| i.upper).collect(),
            ],
            [
                iv.variance.iter().map(|i| i.lower).collect(),
                iv.variance.iter().map(|i| i.upper).collect(),
            ],
        ],
        None => [
            [vec![f64::NAN; n_cor], vec![f64::NAN; n_cor]],
            [vec![f64::NAN; n_var], vec![f64::NAN; n_var]],
        ],
    }
}

/// Public Rust-callable variant of `ps.gls`. `inputs` follow the module
/// layout `[y, group, time?, variance_covariate?, *x]`. Rows with a null /
/// non-finite value in any used column are dropped (the remaining rows keep
/// their order within each group, which defines the AR(1) / unstructured
/// positions when no time column is given); an engine failure returns the NaN
/// struct.
pub fn gls_fit(inputs: &[Series], kwargs: &GlsKwargs) -> PolarsResult<Series> {
    let f = gls_from_inputs(inputs, kwargs)?;
    let mut cols: Vec<Series> = Vec::new();
    match &f {
        Some(f) => {
            let fit = &f.fit;
            let coef: Vec<f64> = fit.coefficients().iter().copied().collect();
            let se: Vec<f64> = fit.std_errors().iter().copied().collect();
            let t: Vec<f64> = fit.t_values().iter().copied().collect();
            let p: Vec<f64> = fit.p_values().iter().copied().collect();
            let (lo, hi) = fit.conf_int();
            let lo: Vec<f64> = lo.iter().copied().collect();
            let hi: Vec<f64> = hi.iter().copied().collect();
            let cor: Vec<f64> = fit.correlation_params().iter().copied().collect();
            let var: Vec<f64> = fit.variance_params().iter().copied().collect();
            let [[cor_lo, cor_hi], [var_lo, var_hi]] = var_cov_limits(fit);
            let lists: [&[f64]; 12] = [
                &coef, &se, &t, &p, &lo, &hi, &cor, &cor_lo, &cor_hi, &var, &var_lo, &var_hi,
            ];
            for (n, v) in GLS_LISTS.iter().zip(lists) {
                cols.push(list_f64(n, v));
            }
            let (s_lo, s_hi) = fit
                .var_cov_intervals()
                .map_or((f64::NAN, f64::NAN), |iv| (iv.sigma.lower, iv.sigma.upper));
            let scalars = [
                fit.sigma(),
                s_lo,
                s_hi,
                fit.log_likelihood(),
                fit.aic(),
                fit.bic(),
                fit.df_residual(),
            ];
            for (n, v) in GLS_SCALARS.iter().zip(scalars) {
                cols.push(Series::new((*n).into(), &[v]));
            }
            for (n, v) in [
                ("n_params", fit.n_params()),
                ("n_observations", f.n_obs),
                ("n_groups", f.n_groups),
                ("iterations", fit.iterations()),
            ] {
                cols.push(Series::new(n.into(), &[v as u32]));
            }
            cols.push(Series::new("converged".into(), &[fit.converged()]));
        }
        None => {
            for n in GLS_LISTS {
                cols.push(list_f64(n, &[]));
            }
            for n in GLS_SCALARS {
                cols.push(Series::new((*n).into(), &[f64::NAN]));
            }
            for n in ["n_params", "n_observations", "n_groups", "iterations"] {
                cols.push(Series::new(n.into(), &[0u32]));
            }
            cols.push(Series::new("converged".into(), &[false]));
        }
    }
    StructChunked::from_series("gls".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// GLS fit expression (`ps.gls`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=gls_output_dtype)]
fn pl_gls(inputs: &[Series], kwargs: GlsKwargs) -> PolarsResult<Series> {
    gls_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of `ps.gls_summary`: one row per coefficient
/// (`intercept` when fitted, then `x1..xp`) with the t statistic and p-value
/// on `N − p` d.f. (`summary.gls`) and the `intervals(fit, which = "coef")`
/// limits.
pub fn gls_summary_fit(inputs: &[Series], kwargs: &GlsKwargs) -> PolarsResult<Series> {
    let Some(f) = gls_from_inputs(inputs, kwargs)? else {
        return inference_summary_nan_output();
    };
    let fit = &f.fit;
    let p = f.data.x.len();
    let mut terms: Vec<String> = Vec::new();
    if kwargs.with_intercept {
        terms.push("intercept".to_string());
    }
    terms.extend((1..=p).map(|j| format!("x{j}")));
    let (lo, hi) = fit.conf_int();
    inference_summary_output(
        terms,
        fit.coefficients().iter().copied().collect(),
        fit.std_errors().iter().copied().collect(),
        fit.t_values().iter().copied().collect(),
        fit.p_values().iter().copied().collect(),
        lo.iter().copied().collect(),
        hi.iter().copied().collect(),
    )
}

/// GLS coefficient summary expression (`ps.gls_summary`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=inference_summary_output_dtype)]
fn pl_gls_summary(inputs: &[Series], kwargs: GlsKwargs) -> PolarsResult<Series> {
    gls_summary_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn gls_predict_output_dtype(input_fields: &[Field], kwargs: GlsKwargs) -> PolarsResult<Field> {
    predict_output_dtype_with_prefix(
        input_fields,
        PredictKwargs {
            prefix: kwargs.prefix,
        },
    )
}

/// Public Rust-callable variant of `ps.gls_predict`: refits on the usable
/// rows, then predicts the mean `x'β̂` of every row with finite features,
/// with a confidence interval for the mean `± t_{N−p} √(x'Vx)` at
/// `conf_level`.
pub fn gls_predict_fit(inputs: &[Series], kwargs: &GlsKwargs) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let prefix = &kwargs.prefix;
    let Some(f) = gls_from_inputs(inputs, kwargs)? else {
        return prediction_nan_output_with_prefix(n, prefix);
    };
    let rows: Vec<usize> = (0..n).filter(|&i| f.data.predictable(i)).collect();
    let x = Mat::from_fn(rows.len(), f.data.x.len(), |r, j| f.data.x[j][rows[r]]);
    let (mean, se) = f.fit.predict_with_se(&x);
    let q = StudentsT::new(0.0, 1.0, f.fit.df_residual())
        .map(|t| t.inverse_cdf(0.5 + kwargs.conf_level / 2.0))
        .unwrap_or(f64::NAN);
    let mut pred = vec![f64::NAN; n];
    let mut lower = vec![f64::NAN; n];
    let mut upper = vec![f64::NAN; n];
    for (r, &i) in rows.iter().enumerate() {
        pred[i] = mean[r];
        lower[i] = mean[r] - q * se[r];
        upper[i] = mean[r] + q * se[r];
    }
    prediction_output_with_prefix(pred, lower, upper, prefix)
}

/// GLS prediction expression (`ps.gls_predict`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=gls_predict_output_dtype)]
fn pl_gls_predict(inputs: &[Series], kwargs: GlsKwargs) -> PolarsResult<Series> {
    gls_predict_fit(inputs, &kwargs)
}
