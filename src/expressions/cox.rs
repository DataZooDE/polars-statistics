//! Cox proportional hazards regression expressions (`ps.coxph`,
//! `ps.coxph_summary`, `ps.coxph_predict`, `ps.cox_zph`).
//!
//! Wraps `anofox_regression::survival::cox` — the partial-likelihood fit of
//! R's `survival::coxph` (Efron or Breslow ties, case weights, offsets,
//! strata, counting-process `(entry, time]` data, a ridge penalty), its
//! cluster-robust covariance, Harrell's C / `rms::cph` R², the
//! Grambsch–Therneau proportional-hazards test (`cox.zph`) and predicted
//! survival curves (`survfit.coxph`).
//!
//! Every scalar option travels in one named serde kwargs struct,
//! [`CoxKwargs`]. `args` carry only per-row data, in the fixed order
//! `[time, event, entry?, weights?, offset?, strata?, cluster?, *x]`, where
//! each optional column is present exactly when its `has_*` flag is set.

use std::collections::BTreeMap;

use faer::Mat;
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};

use anofox_regression::survival::cox::{coxph, CoxFit, CoxInput, CoxOptions, Ties, ZphTransform};

#[cfg(feature = "python")]
use crate::expressions::penalized_glm::inference_summary_output_dtype;
use crate::expressions::penalized_glm::{inference_summary_nan_output, inference_summary_output};
#[cfg(feature = "python")]
use crate::expressions::regression::{predict_output_dtype_with_prefix, PredictKwargs};
use crate::expressions::regression::{
    prediction_nan_output_with_prefix, prediction_output_with_prefix,
};

/// Named kwargs shared by every Cox expression.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct CoxKwargs {
    /// Tie handling: `"efron"` (default) or `"breslow"`.
    pub ties: String,
    /// Ridge penalty `λ/2 Σβ²` (0 = none).
    pub ridge: f64,
    /// Maximum Newton iterations (coxph: 20).
    pub max_iter: usize,
    /// Convergence tolerance `|1 − ℓ_old/ℓ_new|` (coxph: 1e-9).
    pub tol: f64,
    /// Confidence level for coefficient intervals and predicted survival.
    pub conf_level: f64,
    /// Merge near-equal times as R's `Surv(..., timefix = TRUE)`.
    pub timefix: bool,
    /// An entry-time column follows `event` (counting-process data).
    pub has_entry: bool,
    /// A case-weight column follows.
    pub has_weights: bool,
    /// An offset column follows.
    pub has_offset: bool,
    /// A strata column follows.
    pub has_strata: bool,
    /// A cluster column follows (cluster-robust standard errors).
    pub has_cluster: bool,
    /// `coxph_predict` quantity: `"lp"`, `"risk"` or `"survival"`.
    pub kind: String,
    /// Time at which `coxph_predict(kind="survival")` evaluates `S(t | x)`.
    pub t: f64,
    /// Output prefix of `coxph_predict`.
    pub prefix: String,
    /// `cox_zph` time transform: `"km"`, `"rank"`, `"identity"` or `"log"`.
    pub transform: String,
}

impl Default for CoxKwargs {
    fn default() -> Self {
        Self {
            ties: "efron".to_string(),
            ridge: 0.0,
            max_iter: 20,
            tol: 1e-9,
            conf_level: 0.95,
            timefix: true,
            has_entry: false,
            has_weights: false,
            has_offset: false,
            has_strata: false,
            has_cluster: false,
            kind: "lp".to_string(),
            t: f64::NAN,
            prefix: "coxph".to_string(),
            transform: "km".to_string(),
        }
    }
}

/// Parse a tie method (`"efron"` / `"breslow"`, case-insensitive).
pub fn parse_cox_ties(s: &str) -> Result<Ties, String> {
    match s.to_ascii_lowercase().as_str() {
        "efron" => Ok(Ties::Efron),
        "breslow" => Ok(Ties::Breslow),
        other => Err(format!(
            "unknown ties method \"{other}\" (expected \"efron\" or \"breslow\")"
        )),
    }
}

/// Parse a `cox_zph` transform (`"km"`, `"rank"`, `"identity"`, `"log"`).
pub fn parse_zph_transform(s: &str) -> Result<ZphTransform, String> {
    match s.to_ascii_lowercase().as_str() {
        "km" => Ok(ZphTransform::Km),
        "rank" => Ok(ZphTransform::Rank),
        "identity" => Ok(ZphTransform::Identity),
        "log" => Ok(ZphTransform::Log),
        other => Err(format!(
            "unknown cox_zph transform \"{other}\" (expected \"km\", \"rank\", \"identity\" \
             or \"log\")"
        )),
    }
}

/// Build [`CoxOptions`] from the kwargs (config errors are `Err`).
pub fn cox_options(kwargs: &CoxKwargs) -> Result<CoxOptions, String> {
    let ties = parse_cox_ties(&kwargs.ties)?;
    if kwargs.max_iter < 1 {
        return Err(format!("max_iter must be >= 1, got {}", kwargs.max_iter));
    }
    if kwargs.tol.is_nan() || kwargs.tol <= 0.0 {
        return Err(format!("tol must be > 0, got {}", kwargs.tol));
    }
    if kwargs.ridge.is_nan() || kwargs.ridge < 0.0 {
        return Err(format!("ridge must be >= 0, got {}", kwargs.ridge));
    }
    if !(kwargs.conf_level > 0.0 && kwargs.conf_level < 1.0) {
        return Err(format!(
            "conf_level must be in (0, 1), got {}",
            kwargs.conf_level
        ));
    }
    Ok(CoxOptions::default()
        .ties(ties)
        .max_iter(kwargs.max_iter)
        .eps(kwargs.tol)
        .ridge(kwargs.ridge)
        .conf_level(kwargs.conf_level)
        .timefix(kwargs.timefix))
}

/// Dense 0-based codes of a label column, in sorted label order (numeric
/// columns sort numerically, others by their string form); `None` for a
/// null label.
pub(crate) fn label_codes(s: &Series) -> Result<Vec<Option<usize>>, String> {
    if s.dtype().is_primitive_numeric() || s.dtype() == &DataType::Boolean {
        let ca = super::inputs::as_f64(s).map_err(|e| e.to_string())?;
        let vals: Vec<Option<f64>> = (0..ca.len())
            .map(|i| ca.get(i).filter(|x| x.is_finite()))
            .collect();
        let mut uniq: Vec<f64> = vals.iter().flatten().copied().collect();
        uniq.sort_by(|a, b| a.total_cmp(b));
        uniq.dedup();
        Ok(vals
            .iter()
            .map(|v| v.and_then(|x| uniq.binary_search_by(|u| u.total_cmp(&x)).ok()))
            .collect())
    } else {
        let cast = s.cast(&DataType::String).map_err(|e| e.to_string())?;
        let ca = cast.str().map_err(|e| e.to_string())?;
        let mut map: BTreeMap<String, usize> = BTreeMap::new();
        for v in (0..ca.len()).filter_map(|i| ca.get(i)) {
            map.insert(v.to_string(), 0);
        }
        for (k, (_, code)) in map.iter_mut().enumerate() {
            *code = k;
        }
        Ok((0..ca.len()).map(|i| ca.get(i).map(|x| map[x])).collect())
    }
}

/// Parse an event column: Boolean as-is, numeric must be `0`/`1`.
pub(crate) fn event_values(s: &Series) -> Result<Vec<Option<bool>>, String> {
    if s.dtype() == &DataType::Boolean {
        let ca = s.bool().map_err(|e| e.to_string())?;
        return Ok((0..ca.len()).map(|i| ca.get(i)).collect());
    }
    let casted = s
        .cast(&DataType::Float64)
        .map_err(|e| format!("event column must be boolean or numeric: {e}"))?;
    let ca = casted.f64().map_err(|e| e.to_string())?;
    (0..ca.len())
        .map(|i| match ca.get(i) {
            None => Ok(None),
            Some(x) if x.is_nan() => Ok(None),
            Some(0.0) => Ok(Some(false)),
            Some(1.0) => Ok(Some(true)),
            Some(x) => Err(format!(
                "event must be boolean or 0/1 (got {x}); R's 1/2 coding is not accepted"
            )),
        })
        .collect()
}

fn f64_values(s: &Series) -> Result<Vec<f64>, String> {
    let ca = super::inputs::as_f64(s).map_err(|e| e.to_string())?;
    Ok((0..ca.len())
        .map(|i| ca.get(i).unwrap_or(f64::NAN))
        .collect())
}

/// Per-row data of a Cox expression, every column at full length.
pub(crate) struct CoxRows {
    pub time: Vec<f64>,
    pub event: Vec<Option<bool>>,
    pub entry: Option<Vec<f64>>,
    pub weights: Option<Vec<f64>>,
    pub offset: Option<Vec<f64>>,
    pub strata: Option<Vec<Option<usize>>>,
    pub cluster: Option<Vec<Option<usize>>>,
    /// Column-major features.
    pub x: Vec<Vec<f64>>,
}

impl CoxRows {
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.time.len()
    }

    /// Whether row `i` has finite covariates (and a stratum when
    /// stratified), i.e. can be predicted.
    pub fn predictable(&self, i: usize) -> bool {
        self.x.iter().all(|c| c[i].is_finite())
            && self.strata.as_ref().is_none_or(|s| s[i].is_some())
    }

    /// Whether row `i` enters the fit.
    pub fn usable(&self, i: usize) -> bool {
        self.predictable(i)
            && self.time[i].is_finite()
            && self.event[i].is_some()
            && self.entry.as_ref().is_none_or(|v| v[i].is_finite())
            && self.weights.as_ref().is_none_or(|v| v[i].is_finite())
            && self.offset.as_ref().is_none_or(|v| v[i].is_finite())
            && self.cluster.as_ref().is_none_or(|v| v[i].is_some())
    }
}

/// Split `inputs` into [`CoxRows`] following the `has_*` flags.
pub(crate) fn cox_rows(inputs: &[Series], kwargs: &CoxKwargs) -> Result<CoxRows, String> {
    let mut k = 2;
    let mut next = || {
        let s = &inputs[k];
        k += 1;
        s
    };
    let entry = kwargs.has_entry.then(|| f64_values(next())).transpose()?;
    let weights = kwargs.has_weights.then(|| f64_values(next())).transpose()?;
    let offset = kwargs.has_offset.then(|| f64_values(next())).transpose()?;
    let strata = kwargs.has_strata.then(|| label_codes(next())).transpose()?;
    let cluster = kwargs
        .has_cluster
        .then(|| label_codes(next()))
        .transpose()?;
    let x = inputs[k..]
        .iter()
        .map(f64_values)
        .collect::<Result<Vec<_>, _>>()?;
    if x.is_empty() {
        return Err("coxph needs at least one covariate".to_string());
    }
    Ok(CoxRows {
        time: f64_values(&inputs[0])?,
        event: event_values(&inputs[1])?,
        entry,
        weights,
        offset,
        strata,
        cluster,
        x,
    })
}

/// A fit on the usable rows plus the bookkeeping needed downstream.
pub(crate) struct CoxFitted {
    pub fit: CoxFit,
    /// Cluster code per fitted row (when a cluster column was given).
    pub cluster: Option<Vec<usize>>,
}

/// Fit the Cox model on the usable rows of `data`.
pub(crate) fn fit_cox_rows(data: &CoxRows, options: &CoxOptions) -> Result<CoxFitted, String> {
    let rows: Vec<usize> = (0..data.len()).filter(|&i| data.usable(i)).collect();
    let pick = |v: &Vec<f64>| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
    let time = pick(&data.time);
    let event: Vec<bool> = rows.iter().map(|&i| data.event[i] == Some(true)).collect();
    let entry = data.entry.as_ref().map(pick);
    let weights = data.weights.as_ref().map(pick);
    let offset = data.offset.as_ref().map(pick);
    let strata: Option<Vec<usize>> = data
        .strata
        .as_ref()
        .map(|s| rows.iter().map(|&i| s[i].unwrap_or(0)).collect());
    let cluster: Option<Vec<usize>> = data
        .cluster
        .as_ref()
        .map(|s| rows.iter().map(|&i| s[i].unwrap_or(0)).collect());
    let x = Mat::from_fn(rows.len(), data.x.len(), |r, j| data.x[j][rows[r]]);
    let mut input = CoxInput::new(&time, &event);
    if let Some(v) = entry.as_deref() {
        input = input.entry(v);
    }
    if let Some(v) = weights.as_deref() {
        input = input.weights(v);
    }
    if let Some(v) = offset.as_deref() {
        input = input.offset(v);
    }
    if let Some(v) = strata.as_deref() {
        input = input.strata(v);
    }
    let fit = coxph(&x, &input, options).map_err(|e| e.to_string())?;
    Ok(CoxFitted { fit, cluster })
}

/// Two-sided normal p-value of `z`.
fn normal_p(z: f64) -> f64 {
    match Normal::new(0.0, 1.0) {
        Ok(d) if z.is_finite() => 2.0 * d.cdf(-z.abs()),
        _ => f64::NAN,
    }
}

/// `1 − (1 − level)/2` standard normal quantile.
pub fn cox_normal_crit(level: f64) -> f64 {
    Normal::new(0.0, 1.0)
        .map(|d| d.inverse_cdf((0.5 + level / 2.0).clamp(1e-12, 1.0 - 1e-12)))
        .unwrap_or(f64::NAN)
}

/// χ² upper-tail p-value on `df` degrees of freedom.
pub fn chisq_p_value(stat: f64, df: usize) -> f64 {
    ChiSquared::new(df as f64).map_or(f64::NAN, |d| d.sf(stat))
}

/// Standard errors used for z / p / CI: the cluster-robust ones when a
/// cluster column was given, else the model-based ones.
fn reported_se(f: &CoxFitted) -> (Vec<f64>, Vec<f64>) {
    let robust: Vec<f64> = match &f.cluster {
        Some(c) => match f.fit.robust_vcov(c) {
            Ok(v) => (0..v.nrows()).map(|j| v[(j, j)].sqrt()).collect(),
            Err(_) => vec![f64::NAN; f.fit.df],
        },
        None => Vec::new(),
    };
    let se = if robust.is_empty() {
        f.fit.std_errors.clone()
    } else {
        robust.clone()
    };
    (se, robust)
}

// ============================================================================
// coxph (model fit)
// ============================================================================

fn list_f64(name: &str, v: &[f64]) -> Series {
    Series::new(name.into(), &[Series::new("item".into(), v)])
}

const COXPH_SCALARS: &[&str] = &[
    "log_likelihood",
    "null_log_likelihood",
    "lr_test",
    "lr_p_value",
    "wald_test",
    "wald_p_value",
    "score_test",
    "score_p_value",
    "concordance",
    "dxy",
    "r_squared",
];

const COXPH_LISTS: &[&str] = &[
    "coefficients",
    "std_errors",
    "z_values",
    "p_values",
    "hazard_ratios",
    "robust_std_errors",
];

/// Output schema of `pl_coxph`.
pub fn coxph_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = COXPH_LISTS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::List(Box::new(DataType::Float64))))
        .collect();
    fields.extend(
        COXPH_SCALARS
            .iter()
            .map(|n| Field::new((*n).into(), DataType::Float64)),
    );
    for n in ["df", "n_observations", "n_events", "iterations"] {
        fields.push(Field::new(n.into(), DataType::UInt32));
    }
    fields.push(Field::new("converged".into(), DataType::Boolean));
    Ok(Field::new("coxph".into(), DataType::Struct(fields)))
}

fn coxph_output(f: Option<&CoxFitted>) -> PolarsResult<Series> {
    let mut cols: Vec<Series> = Vec::new();
    match f {
        Some(f) => {
            let fit = &f.fit;
            let (se, robust) = reported_se(f);
            let z: Vec<f64> = fit
                .coefficients
                .iter()
                .zip(&se)
                .map(|(b, s)| b / s)
                .collect();
            let p: Vec<f64> = z.iter().map(|&v| normal_p(v)).collect();
            let hr: Vec<f64> = fit.coefficients.iter().map(|b| b.exp()).collect();
            let lists: [&[f64]; 6] = [&fit.coefficients, &fit.std_errors, &z, &p, &hr, &robust];
            for (n, v) in COXPH_LISTS.iter().zip(lists) {
                cols.push(list_f64(n, v));
            }
            let scalars = [
                fit.loglik.1,
                fit.loglik.0,
                fit.lr_test,
                chisq_p_value(fit.lr_test, fit.df),
                fit.wald_test,
                chisq_p_value(fit.wald_test, fit.df),
                fit.score_test,
                chisq_p_value(fit.score_test, fit.df),
                fit.concordance(),
                fit.dxy(),
                fit.r2(),
            ];
            for (n, v) in COXPH_SCALARS.iter().zip(scalars) {
                cols.push(Series::new((*n).into(), &[v]));
            }
            for (n, v) in [
                ("df", fit.df),
                ("n_observations", fit.n),
                ("n_events", fit.n_events),
                ("iterations", fit.iterations),
            ] {
                cols.push(Series::new(n.into(), &[v as u32]));
            }
            cols.push(Series::new("converged".into(), &[fit.converged]));
        }
        None => {
            for n in COXPH_LISTS {
                cols.push(list_f64(n, &[]));
            }
            for n in COXPH_SCALARS {
                cols.push(Series::new((*n).into(), &[f64::NAN]));
            }
            for n in ["df", "n_observations", "n_events", "iterations"] {
                cols.push(Series::new(n.into(), &[0u32]));
            }
            cols.push(Series::new("converged".into(), &[false]));
        }
    }
    StructChunked::from_series("coxph".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Fit from raw inputs; config errors are `Err(PolarsError)`, data / engine
/// errors are `Ok(None)`.
fn fit_from_inputs(inputs: &[Series], kwargs: &CoxKwargs) -> PolarsResult<Option<CoxFitted>> {
    let options = cox_options(kwargs).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let data = match cox_rows(inputs, kwargs) {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    Ok(fit_cox_rows(&data, &options).ok())
}

/// Public Rust-callable variant of `ps.coxph`. `inputs` follow the module
/// layout `[time, event, entry?, weights?, offset?, strata?, cluster?, *x]`.
/// Rows with a null / non-finite value in any used column are dropped; an
/// event coding error or an engine failure returns the NaN struct.
pub fn coxph_fit(inputs: &[Series], kwargs: &CoxKwargs) -> PolarsResult<Series> {
    let f = fit_from_inputs(inputs, kwargs)?;
    coxph_output(f.as_ref())
}

/// Cox proportional hazards fit expression (`ps.coxph`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=coxph_output_dtype)]
fn pl_coxph(inputs: &[Series], kwargs: CoxKwargs) -> PolarsResult<Series> {
    coxph_fit(inputs, &kwargs)
}

// ============================================================================
// coxph_summary (tidy coefficient table)
// ============================================================================

/// Public Rust-callable variant of `ps.coxph_summary`: one row per
/// covariate (`x1..xp`) with the log-hazard-ratio estimate, its standard
/// error (cluster-robust when a cluster column is given), Wald z, p-value
/// and confidence interval.
pub fn coxph_summary_fit(inputs: &[Series], kwargs: &CoxKwargs) -> PolarsResult<Series> {
    let Some(f) = fit_from_inputs(inputs, kwargs)? else {
        return inference_summary_nan_output();
    };
    let (se, _) = reported_se(&f);
    let zc = cox_normal_crit(kwargs.conf_level);
    let beta = &f.fit.coefficients;
    let z: Vec<f64> = beta.iter().zip(&se).map(|(b, s)| b / s).collect();
    inference_summary_output(
        (1..=beta.len()).map(|j| format!("x{j}")).collect(),
        beta.clone(),
        se.clone(),
        z.clone(),
        z.iter().map(|&v| normal_p(v)).collect(),
        beta.iter().zip(&se).map(|(b, s)| b - zc * s).collect(),
        beta.iter().zip(&se).map(|(b, s)| b + zc * s).collect(),
    )
}

/// Cox coefficient summary expression (`ps.coxph_summary`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=inference_summary_output_dtype)]
fn pl_coxph_summary(inputs: &[Series], kwargs: CoxKwargs) -> PolarsResult<Series> {
    coxph_summary_fit(inputs, &kwargs)
}

// ============================================================================
// coxph_predict (per-row lp / risk / survival at t)
// ============================================================================

#[cfg(feature = "python")]
fn coxph_predict_output_dtype(input_fields: &[Field], kwargs: CoxKwargs) -> PolarsResult<Field> {
    predict_output_dtype_with_prefix(
        input_fields,
        PredictKwargs {
            prefix: kwargs.prefix,
        },
    )
}

/// Public Rust-callable variant of `ps.coxph_predict`. Refits on the usable
/// rows, then predicts every row with finite covariates (and a stratum,
/// when stratified):
///
/// * `kind="lp"`: the uncentred linear predictor `x'β` (+ the row's offset
///   when an offset column is given); `lower`/`upper` are NaN.
/// * `kind="risk"`: `exp(lp)`; `lower`/`upper` are NaN.
/// * `kind="survival"`: `S(t | x)` from `survfit.coxph` (the step function
///   at `t` of the predicted curve in the row's stratum, offset ignored) with
///   its log-scale confidence limits.
pub fn coxph_predict_fit(inputs: &[Series], kwargs: &CoxKwargs) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let prefix = &kwargs.prefix;
    let kind = kwargs.kind.to_ascii_lowercase();
    if !["lp", "risk", "survival"].contains(&kind.as_str()) {
        return Err(polars_err!(ComputeError:
            "coxph_predict: unknown type \"{}\" (expected \"lp\", \"risk\" or \"survival\")",
            kwargs.kind));
    }
    if kind == "survival" && !(kwargs.t.is_finite() && kwargs.t >= 0.0) {
        return Err(polars_err!(ComputeError:
            "coxph_predict: t must be finite and >= 0 (got {})", kwargs.t));
    }
    let options = cox_options(kwargs).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let Ok(data) = cox_rows(inputs, kwargs) else {
        return prediction_nan_output_with_prefix(n, prefix);
    };
    let Ok(f) = fit_cox_rows(&data, &options) else {
        return prediction_nan_output_with_prefix(n, prefix);
    };
    let beta = &f.fit.coefficients;
    let mut pred = vec![f64::NAN; n];
    let mut lower = vec![f64::NAN; n];
    let mut upper = vec![f64::NAN; n];
    for i in (0..n).filter(|&i| data.predictable(i)) {
        let row: Vec<f64> = data.x.iter().map(|c| c[i]).collect();
        if kind == "survival" {
            let stratum = data.strata.as_ref().and_then(|s| s[i]);
            if let Ok(c) = f.fit.predict_survival(&row, stratum) {
                let k = c.time.partition_point(|&s| s <= kwargs.t);
                if k == 0 {
                    (pred[i], lower[i], upper[i]) = (1.0, 1.0, 1.0);
                } else {
                    (pred[i], lower[i], upper[i]) = (c.surv[k - 1], c.lower[k - 1], c.upper[k - 1]);
                }
            }
        } else {
            let off = data.offset.as_ref().map_or(0.0, |o| o[i]);
            let lp: f64 = row.iter().zip(beta).map(|(x, b)| x * b).sum::<f64>() + off;
            pred[i] = if kind == "risk" { lp.exp() } else { lp };
        }
    }
    prediction_output_with_prefix(pred, lower, upper, prefix)
}

/// Cox prediction expression (`ps.coxph_predict`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=coxph_predict_output_dtype)]
fn pl_coxph_predict(inputs: &[Series], kwargs: CoxKwargs) -> PolarsResult<Series> {
    coxph_predict_fit(inputs, &kwargs)
}

// ============================================================================
// cox_zph (proportional-hazards test)
// ============================================================================

/// Output schema of `pl_cox_zph`: per-term lists `term`, `chisq`, `df`,
/// `p_value`, plus the global test.
pub fn cox_zph_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("term".into(), DataType::List(Box::new(DataType::String))),
        Field::new("chisq".into(), DataType::List(Box::new(DataType::Float64))),
        Field::new("df".into(), DataType::List(Box::new(DataType::UInt32))),
        Field::new(
            "p_value".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("global_chisq".into(), DataType::Float64),
        Field::new("global_df".into(), DataType::UInt32),
        Field::new("global_p_value".into(), DataType::Float64),
    ];
    Ok(Field::new("cox_zph".into(), DataType::Struct(fields)))
}

fn cox_zph_output(
    terms: Vec<String>,
    chisq: Vec<f64>,
    df: Vec<u32>,
    p: Vec<f64>,
    global: (f64, u32, f64),
) -> PolarsResult<Series> {
    let cols = [
        Series::new("term".into(), &[Series::new("item".into(), terms)]),
        list_f64("chisq", &chisq),
        Series::new("df".into(), &[Series::new("item".into(), df)]),
        list_f64("p_value", &p),
        Series::new("global_chisq".into(), &[global.0]),
        Series::new("global_df".into(), &[global.1]),
        Series::new("global_p_value".into(), &[global.2]),
    ];
    StructChunked::from_series("cox_zph".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Public Rust-callable variant of `ps.cox_zph`: the Grambsch–Therneau
/// score test of proportional hazards (`survival::cox.zph`, survival ≥ 3),
/// one row per covariate plus the global test.
pub fn cox_zph_fit(inputs: &[Series], kwargs: &CoxKwargs) -> PolarsResult<Series> {
    let transform =
        parse_zph_transform(&kwargs.transform).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let nan = || cox_zph_output(vec![], vec![], vec![], vec![], (f64::NAN, 0, f64::NAN));
    let Some(f) = fit_from_inputs(inputs, kwargs)? else {
        return nan();
    };
    match f.fit.cox_zph(transform, None) {
        Ok(z) => cox_zph_output(
            (1..=z.terms.len()).map(|j| format!("x{j}")).collect(),
            z.terms.iter().map(|t| t.chisq).collect(),
            z.terms.iter().map(|t| t.df as u32).collect(),
            z.terms.iter().map(|t| t.p_value).collect(),
            (z.global.chisq, z.global.df as u32, z.global.p_value),
        ),
        Err(_) => nan(),
    }
}

/// Proportional-hazards test expression (`ps.cox_zph`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=cox_zph_output_dtype)]
fn pl_cox_zph(inputs: &[Series], kwargs: CoxKwargs) -> PolarsResult<Series> {
    cox_zph_fit(inputs, &kwargs)
}
