//! Ordinal-outcome and multi-class expressions: cumulative link models
//! (`ps.ordinal`, `ps.ordinal_summary`, `ps.ordinal_predict`,
//! `ps.ordinal_predict_proba`, `ps.ordinal_po_test`), the continuation-ratio
//! model (`ps.continuation_ratio`, `ps.continuation_ratio_summary`,
//! `ps.continuation_ratio_predict`) and multinomial logistic regression
//! (`ps.multinomial_logistic`, `ps.multinomial_logistic_predict`).
//!
//! Wraps `anofox_regression::solvers::{OrdinalRegressor,
//! ContinuationRatioRegressor, MultinomialLogisticRegressor}`.
//!
//! # Outcome encoding
//!
//! Every expression receives the outcome twice: `y.to_physical()` and
//! `y.cast(pl.String)` (the Python wrappers add both). A numeric or boolean
//! physical column is used as is: its sorted distinct values are the ordered
//! levels. A string physical column (a `String` outcome) is coded `0..k-1` in
//! lexicographic order. A `pl.Enum` outcome arrives as its physical codes, so
//! the level order is the Enum's category order. The string column supplies
//! the `labels` reported for each level.
//!
//! # Sign convention (cumulative link models)
//!
//! `P(Y >= y_{j+1} | x) = F(alpha_j + x'beta)` with decreasing intercepts
//! `alpha_j`, exactly `rms::orm` / `rms::lrm`. `MASS::polr` writes
//! `P(Y <= y_j | x) = F(zeta_j - x'beta)`: the same `beta`, and
//! `zeta_j = -alpha_j` (reported as `thresholds`). A positive coefficient
//! shifts the distribution towards higher levels.

use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;
use statrs::distribution::{ContinuousCDF, Normal};

use anofox_regression::inference::ClusterOptions;
use anofox_regression::solvers::{
    ContinuationRatioRegressor, FittedContinuationRatio, FittedMultinomialLogistic, FittedOrdinal,
    IterativeFit, MultinomialLogisticRegressor, OrdinalLink, OrdinalQuantileMethod,
    OrdinalRegressor,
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

// ============================================================================
// Shared helpers
// ============================================================================

/// Per-row values of an outcome plus the label of each distinct value.
pub(crate) struct Outcome {
    /// Level value per row (`None` = missing).
    pub values: Vec<Option<f64>>,
    /// `(value, label)` for every distinct value, sorted by value.
    pub labels: Vec<(f64, String)>,
}

impl Outcome {
    /// The label of `level` (its numeric form when unknown).
    pub fn label(&self, level: f64) -> String {
        match self.labels.binary_search_by(|(v, _)| v.total_cmp(&level)) {
            Ok(k) => self.labels[k].1.clone(),
            Err(_) => fmt_level(level),
        }
    }
}

fn fmt_level(v: f64) -> String {
    format!("{v}")
}

/// Decode the `(physical, label)` outcome pair (see the module docs).
pub(crate) fn outcome(physical: &Series, label: &Series) -> Result<Outcome, String> {
    let values: Vec<Option<f64>> = if physical.dtype().is_primitive_numeric()
        || physical.dtype().is_bool()
        || physical.dtype().is_null()
    {
        let ca = super::inputs::as_f64(physical).map_err(|e| e.to_string())?;
        (0..ca.len())
            .map(|i| ca.get(i).filter(|v| v.is_finite()))
            .collect()
    } else {
        label_codes(physical)?
            .into_iter()
            .map(|c| c.map(|c| c as f64))
            .collect()
    };
    let lab = label.cast(&DataType::String).map_err(|e| e.to_string())?;
    let lab = lab.str().map_err(|e| e.to_string())?;
    let mut labels: Vec<(f64, String)> = Vec::new();
    for (i, v) in values.iter().enumerate() {
        let Some(v) = *v else { continue };
        if let Err(k) = labels.binary_search_by(|(u, _)| u.total_cmp(&v)) {
            // a label that is just the value itself (a numeric outcome) is
            // formatted as the classes do ("2", not "2.0")
            let text = match lab.get(i) {
                Some(t) if t.trim().parse::<f64>().ok() != Some(v) => t.to_string(),
                _ => fmt_level(v),
            };
            labels.insert(k, (v, text));
        }
    }
    Ok(Outcome { values, labels })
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

fn list_str(name: &str, v: &[String]) -> Series {
    Series::new(name.into(), &[Series::new("item".into(), v)])
}

fn list_f64_dtype() -> DataType {
    DataType::List(Box::new(DataType::Float64))
}

fn list_str_dtype() -> DataType {
    DataType::List(Box::new(DataType::String))
}

/// Two-sided normal p-value of `z`.
fn normal_p(z: f64) -> f64 {
    match Normal::new(0.0, 1.0) {
        Ok(d) if z.is_finite() => 2.0 * d.cdf(-z.abs()),
        _ => f64::NAN,
    }
}

/// `1 − (1 − level)/2` standard normal quantile.
fn normal_crit(level: f64) -> f64 {
    Normal::new(0.0, 1.0)
        .map(|d| d.inverse_cdf((0.5 + level / 2.0).clamp(1e-12, 1.0 - 1e-12)))
        .unwrap_or(f64::NAN)
}

fn check_conf_level(level: f64) -> PolarsResult<()> {
    if level > 0.0 && level < 1.0 {
        Ok(())
    } else {
        Err(polars_err!(ComputeError: "conf_level must be in (0, 1), got {}", level))
    }
}

/// Per-row data shared by the three families: the outcome, optional
/// per-row columns and the column-major features.
pub(crate) struct ClassRows {
    pub y: Outcome,
    pub weights: Option<Vec<f64>>,
    pub offset: Option<Vec<f64>>,
    pub cluster: Option<Vec<Option<usize>>>,
    pub x: Vec<Vec<f64>>,
}

impl ClassRows {
    fn len(&self) -> usize {
        self.y.values.len()
    }

    /// Whether row `i` has finite features (can be predicted).
    fn predictable(&self, i: usize) -> bool {
        self.x.iter().all(|c| c[i].is_finite())
    }

    /// Whether row `i` enters the fit.
    fn usable(&self, i: usize) -> bool {
        self.predictable(i)
            && self.y.values[i].is_some()
            && self.weights.as_ref().is_none_or(|v| v[i].is_finite())
            && self.offset.as_ref().is_none_or(|v| v[i].is_finite())
            && self.cluster.as_ref().is_none_or(|v| v[i].is_some())
    }

    fn rows(&self) -> Vec<usize> {
        (0..self.len()).filter(|&i| self.usable(i)).collect()
    }

    fn x_rows(&self, rows: &[usize]) -> Mat<f64> {
        Mat::from_fn(rows.len(), self.x.len(), |r, j| self.x[j][rows[r]])
    }

    fn x_all(&self) -> Mat<f64> {
        Mat::from_fn(self.len(), self.x.len(), |i, j| {
            if self.x[j][i].is_finite() {
                self.x[j][i]
            } else {
                0.0
            }
        })
    }

    fn y_rows(&self, rows: &[usize]) -> Col<f64> {
        Col::from_fn(rows.len(), |r| self.y.values[rows[r]].unwrap_or(f64::NAN))
    }
}

/// Split `inputs` = `[y_physical, y_label, weights?, offset?, cluster?, *x]`.
fn class_rows(
    inputs: &[Series],
    has_weights: bool,
    has_offset: bool,
    has_cluster: bool,
    min_x: usize,
) -> Result<ClassRows, String> {
    let mut k = 2;
    let mut next = || {
        let s = &inputs[k];
        k += 1;
        s
    };
    let weights = has_weights.then(|| f64_values(next())).transpose()?;
    let offset = has_offset.then(|| f64_values(next())).transpose()?;
    let cluster = has_cluster.then(|| label_codes(next())).transpose()?;
    let x = inputs[k..]
        .iter()
        .map(f64_values)
        .collect::<Result<Vec<_>, _>>()?;
    if x.len() < min_x {
        return Err(format!("at least {min_x} feature column(s) are required"));
    }
    Ok(ClassRows {
        y: outcome(&inputs[0], &inputs[1])?,
        weights,
        offset,
        cluster,
        x,
    })
}

/// Shared per-row "class prediction" output: the most probable label and the
/// probability of every level (in level order).
#[cfg(feature = "python")]
fn class_predict_output_dtype(prefix: &str) -> Field {
    Field::new(
        format!("{prefix}_predictions").into(),
        DataType::Struct(vec![
            Field::new(format!("{prefix}_class").into(), DataType::String),
            Field::new(format!("{prefix}_probabilities").into(), list_f64_dtype()),
        ]),
    )
}

fn class_predict_output(
    n: usize,
    probs: Option<(&Mat<f64>, &[usize])>,
    labels: &[String],
    prefix: &str,
) -> PolarsResult<Series> {
    let mut class: Vec<Option<String>> = vec![None; n];
    let mut lists: Vec<Option<Series>> = vec![None; n];
    if let Some((p, rows)) = probs {
        for (r, &i) in rows.iter().enumerate() {
            let row: Vec<f64> = (0..p.ncols()).map(|j| p[(r, j)]).collect();
            let best = (0..row.len()).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            if row.iter().all(|v| v.is_finite()) {
                class[i] = labels.get(best).cloned();
            }
            lists[i] = Some(Series::new("".into(), row));
        }
    }
    let class_s = Series::new(format!("{prefix}_class").into(), class);
    let mut list_s = Series::new(format!("{prefix}_probabilities").into(), lists);
    if list_s.dtype() != &list_f64_dtype() {
        list_s = list_s.cast(&list_f64_dtype())?;
    }
    StructChunked::from_series(
        format!("{prefix}_predictions").into(),
        n,
        [&class_s, &list_s].into_iter(),
    )
    .map(|ca| ca.into_series())
}

// ============================================================================
// Ordinal (cumulative link) models
// ============================================================================

/// Largest number of intercepts (`k − 1`) for which the expressions form the
/// dense `(k − 1 + p)²` covariance (intercept and cluster-robust standard
/// errors, quantile limits); above it those values are NaN. A continuous
/// outcome has one intercept per distinct value.
pub const DENSE_VCOV_MAX_INTERCEPTS: usize = 5000;

/// Named kwargs shared by every ordinal expression.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct OrdinalKwargs {
    /// Link: `"logistic"` (proportional odds), `"probit"`, `"loglog"`,
    /// `"cloglog"` or `"cauchit"`.
    pub link: String,
    /// Ridge penalty `λ/2 Σβ²` on the slopes (0 = none; `orm(penalty=)`).
    pub penalty: f64,
    /// Maximum Newton iterations.
    pub max_iter: usize,
    /// Convergence tolerance of the score.
    pub tol: f64,
    /// Confidence level of the summary and prediction intervals.
    pub conf_level: f64,
    /// A case-weight column follows the outcome.
    pub has_weights: bool,
    /// An offset column follows.
    pub has_offset: bool,
    /// A cluster column follows (`rms::robcov` standard errors).
    pub has_cluster: bool,
    /// `ordinal_predict` quantity: `"mean"`, `"lp"` or `"quantile"`.
    pub kind: String,
    /// Quantile level of `ordinal_predict(type="quantile")`.
    pub q: f64,
    /// Quantile method: `"interpolated"` (rms default) or `"discrete"`.
    pub quantile_method: String,
    /// 0-based feature columns of `ordinal_po_test` (empty = all).
    pub columns: Vec<usize>,
    /// Output prefix of the predict expressions.
    pub prefix: String,
}

impl Default for OrdinalKwargs {
    fn default() -> Self {
        Self {
            link: "logistic".to_string(),
            penalty: 0.0,
            max_iter: 100,
            tol: 1e-10,
            conf_level: 0.95,
            has_weights: false,
            has_offset: false,
            has_cluster: false,
            kind: "mean".to_string(),
            q: 0.5,
            quantile_method: "interpolated".to_string(),
            columns: Vec::new(),
            prefix: "ordinal".to_string(),
        }
    }
}

/// Parse an ordinal link name (case-insensitive).
pub fn parse_ordinal_link(s: &str) -> Result<OrdinalLink, String> {
    match s.to_ascii_lowercase().as_str() {
        "logistic" | "logit" => Ok(OrdinalLink::Logistic),
        "probit" => Ok(OrdinalLink::Probit),
        "loglog" => Ok(OrdinalLink::LogLog),
        "cloglog" => Ok(OrdinalLink::CLogLog),
        "cauchit" => Ok(OrdinalLink::Cauchit),
        other => Err(format!(
            "unknown ordinal link \"{other}\" (expected \"logistic\", \"probit\", \"loglog\", \
             \"cloglog\" or \"cauchit\")"
        )),
    }
}

/// Name of an ordinal link, as accepted by [`parse_ordinal_link`].
pub fn ordinal_link_name(link: OrdinalLink) -> &'static str {
    match link {
        OrdinalLink::Probit => "probit",
        OrdinalLink::LogLog => "loglog",
        OrdinalLink::CLogLog => "cloglog",
        OrdinalLink::Cauchit => "cauchit",
        _ => "logistic",
    }
}

/// Parse a quantile method (`"interpolated"` / `"discrete"`).
pub fn parse_ordinal_quantile_method(s: &str) -> Result<OrdinalQuantileMethod, String> {
    match s.to_ascii_lowercase().as_str() {
        "interpolated" => Ok(OrdinalQuantileMethod::Interpolated),
        "discrete" => Ok(OrdinalQuantileMethod::Discrete),
        other => Err(format!(
            "unknown quantile method \"{other}\" (expected \"interpolated\" or \"discrete\")"
        )),
    }
}

/// Validate the scalar options and build the regressor (without weights /
/// offset).
fn ordinal_builder(
    kwargs: &OrdinalKwargs,
) -> Result<anofox_regression::solvers::OrdinalRegressorBuilder, String> {
    let link = parse_ordinal_link(&kwargs.link)?;
    if kwargs.max_iter < 1 {
        return Err(format!("max_iter must be >= 1, got {}", kwargs.max_iter));
    }
    if kwargs.tol.is_nan() || kwargs.tol <= 0.0 {
        return Err(format!("tol must be > 0, got {}", kwargs.tol));
    }
    if kwargs.penalty.is_nan() || kwargs.penalty < 0.0 {
        return Err(format!("penalty must be >= 0, got {}", kwargs.penalty));
    }
    let mut b = OrdinalRegressor::builder()
        .link(link)
        .max_iterations(kwargs.max_iter)
        .tolerance(kwargs.tol);
    if kwargs.penalty > 0.0 {
        b = b.penalty(kwargs.penalty);
    }
    Ok(b)
}

/// A fitted ordinal model plus the rows it used.
pub(crate) struct OrdinalFitted {
    pub fit: FittedOrdinal,
    pub data: ClassRows,
    pub rows: Vec<usize>,
}

impl OrdinalFitted {
    /// Cluster-robust covariance of `(α, β)` (`rms::robcov`), when a
    /// cluster column was given.
    fn robust_vcov(&self) -> Option<Mat<f64>> {
        let codes = self.data.cluster.as_ref()?;
        if self.fit.intercepts().nrows() > DENSE_VCOV_MAX_INTERCEPTS {
            return None;
        }
        let c: Vec<usize> = self.rows.iter().map(|&i| codes[i].unwrap_or(0)).collect();
        let x = self.data.x_rows(&self.rows);
        let y = self.data.y_rows(&self.rows);
        self.fit
            .cluster_vcov(&x, &y, &[&c], &ClusterOptions::robcov())
            .ok()
    }

    /// Standard errors of `(α, β)` used for inference: cluster-robust when
    /// clustered, else model-based (penalized covariance for a penalized
    /// fit). Returns `(reported, robust_or_empty)`. The intercept standard
    /// errors (and every robust one) need the dense `(k − 1 + p)²`
    /// covariance; beyond [`DENSE_VCOV_MAX_INTERCEPTS`] intercepts (a
    /// continuous outcome with many distinct values) they are NaN and only
    /// the slopes' model-based standard errors are computed (O(k p²)).
    fn reported_se(&self) -> (Vec<f64>, Vec<f64>) {
        let diag =
            |v: &Mat<f64>| -> Vec<f64> { (0..v.nrows()).map(|j| v[(j, j)].sqrt()).collect() };
        let m = self.fit.intercepts().nrows();
        let d = m + self.fit.coefficients().nrows();
        match self.data.cluster {
            Some(_) => {
                let robust = self
                    .robust_vcov()
                    .map_or_else(|| vec![f64::NAN; d], |v| diag(&v));
                (robust.clone(), robust)
            }
            None if m <= DENSE_VCOV_MAX_INTERCEPTS => (diag(&self.fit.vcov()), Vec::new()),
            None => {
                let mut se = vec![f64::NAN; m];
                se.extend(self.fit.std_errors().iter().copied());
                (se, Vec::new())
            }
        }
    }

    fn level_labels(&self) -> Vec<String> {
        self.fit
            .levels()
            .iter()
            .map(|&l| self.data.y.label(l))
            .collect()
    }

    /// Intercept term names `y>=<label>` (rms naming).
    fn intercept_names(&self) -> Vec<String> {
        self.level_labels()
            .into_iter()
            .skip(1)
            .map(|l| format!("y>={l}"))
            .collect()
    }
}

fn ordinal_fit_rows(data: ClassRows, kwargs: &OrdinalKwargs) -> Result<OrdinalFitted, String> {
    let mut b = ordinal_builder(kwargs)?;
    let rows = data.rows();
    if let Some(w) = &data.weights {
        b = b.weights(Col::from_fn(rows.len(), |r| w[rows[r]]));
    }
    if let Some(o) = &data.offset {
        b = b.offset(Col::from_fn(rows.len(), |r| o[rows[r]]));
    }
    let fit = b
        .build()
        .fit(&data.x_rows(&rows), &data.y_rows(&rows))
        .map_err(|e| e.to_string())?;
    Ok(OrdinalFitted { fit, data, rows })
}

/// Fit from raw inputs; config errors are `Err`, data / engine errors
/// `Ok(None)`.
fn ordinal_from_inputs(
    inputs: &[Series],
    kwargs: &OrdinalKwargs,
) -> PolarsResult<Option<OrdinalFitted>> {
    ordinal_builder(kwargs).map_err(|e| polars_err!(ComputeError: "{}", e))?;
    check_conf_level(kwargs.conf_level)?;
    let Ok(data) = class_rows(
        inputs,
        kwargs.has_weights,
        kwargs.has_offset,
        kwargs.has_cluster,
        0,
    ) else {
        return Ok(None);
    };
    Ok(ordinal_fit_rows(data, kwargs).ok())
}

const ORDINAL_LISTS: &[&str] = &[
    "levels",
    "counts",
    "intercepts",
    "thresholds",
    "intercept_std_errors",
    "coefficients",
    "std_errors",
    "z_values",
    "p_values",
    "robust_std_errors",
];

const ORDINAL_SCALARS: &[&str] = &[
    "log_likelihood",
    "null_log_likelihood",
    "lr_chisq",
    "lr_df",
    "lr_p_value",
    "aic",
];

/// Output schema of `pl_ordinal`.
pub fn ordinal_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("labels".into(), list_str_dtype())];
    fields.extend(
        ORDINAL_LISTS
            .iter()
            .map(|n| Field::new((*n).into(), list_f64_dtype())),
    );
    fields.extend(
        ORDINAL_SCALARS
            .iter()
            .map(|n| Field::new((*n).into(), DataType::Float64)),
    );
    for n in ["n_observations", "iterations"] {
        fields.push(Field::new(n.into(), DataType::UInt32));
    }
    fields.push(Field::new("converged".into(), DataType::Boolean));
    Ok(Field::new("ordinal".into(), DataType::Struct(fields)))
}

fn ordinal_output(f: Option<&OrdinalFitted>) -> PolarsResult<Series> {
    let mut cols: Vec<Series> = Vec::new();
    match f {
        Some(f) => {
            let fit = &f.fit;
            let m = fit.intercepts().nrows();
            let (se, robust) = f.reported_se();
            let alpha: Vec<f64> = fit.intercepts().iter().copied().collect();
            let beta: Vec<f64> = fit.coefficients().iter().copied().collect();
            let zeta: Vec<f64> = alpha.iter().map(|a| -a).collect();
            let z: Vec<f64> = beta.iter().zip(&se[m..]).map(|(b, s)| b / s).collect();
            let p: Vec<f64> = z.iter().map(|&v| normal_p(v)).collect();
            cols.push(list_str("labels", &f.level_labels()));
            let lists: [&[f64]; 10] = [
                fit.levels(),
                fit.counts(),
                &alpha,
                &zeta,
                &se[..m],
                &beta,
                &se[m..],
                &z,
                &p,
                &robust,
            ];
            for (n, v) in ORDINAL_LISTS.iter().zip(lists) {
                cols.push(list_f64(n, v));
            }
            let scalars = [
                fit.log_likelihood(),
                fit.null_log_likelihood(),
                fit.lr_chisq(),
                fit.effective_df(),
                fit.lr_p_value(),
                fit.aic(),
            ];
            for (n, v) in ORDINAL_SCALARS.iter().zip(scalars) {
                cols.push(Series::new((*n).into(), &[v]));
            }
            cols.push(Series::new(
                "n_observations".into(),
                &[fit.n_observations() as u32],
            ));
            cols.push(Series::new("iterations".into(), &[fit.iterations() as u32]));
            cols.push(Series::new("converged".into(), &[fit.converged()]));
        }
        None => {
            cols.push(list_str("labels", &[]));
            for n in ORDINAL_LISTS {
                cols.push(list_f64(n, &[]));
            }
            for n in ORDINAL_SCALARS {
                cols.push(Series::new((*n).into(), &[f64::NAN]));
            }
            for n in ["n_observations", "iterations"] {
                cols.push(Series::new(n.into(), &[0u32]));
            }
            cols.push(Series::new("converged".into(), &[false]));
        }
    }
    StructChunked::from_series("ordinal".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Public Rust-callable variant of `ps.ordinal`. `inputs` are
/// `[y_physical, y_label, weights?, offset?, cluster?, *x]` (see the module
/// docs for the outcome encoding). Rows with a null / non-finite value in any
/// used column are dropped; an engine failure returns the NaN struct.
pub fn ordinal_fit(inputs: &[Series], kwargs: &OrdinalKwargs) -> PolarsResult<Series> {
    let f = ordinal_from_inputs(inputs, kwargs)?;
    ordinal_output(f.as_ref())
}

/// Cumulative link model fit expression (`ps.ordinal`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ordinal_output_dtype)]
fn pl_ordinal(inputs: &[Series], kwargs: OrdinalKwargs) -> PolarsResult<Series> {
    ordinal_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of `ps.ordinal_summary`: one row per
/// intercept (`y>=<label>`, `α_j` of `P(Y >= y_{j+1})`) then per slope
/// (`x1..xp`), with Wald z inference (cluster-robust when a cluster column is
/// given) and normal confidence intervals.
pub fn ordinal_summary_fit(inputs: &[Series], kwargs: &OrdinalKwargs) -> PolarsResult<Series> {
    let Some(f) = ordinal_from_inputs(inputs, kwargs)? else {
        return inference_summary_nan_output();
    };
    let (se, _) = f.reported_se();
    let mut terms = f.intercept_names();
    terms.extend((1..=f.fit.coefficients().nrows()).map(|j| format!("x{j}")));
    let est: Vec<f64> = f
        .fit
        .intercepts()
        .iter()
        .chain(f.fit.coefficients().iter())
        .copied()
        .collect();
    let zc = normal_crit(kwargs.conf_level);
    let z: Vec<f64> = est.iter().zip(&se).map(|(b, s)| b / s).collect();
    inference_summary_output(
        terms,
        est.clone(),
        se.clone(),
        z.clone(),
        z.iter().map(|&v| normal_p(v)).collect(),
        est.iter().zip(&se).map(|(b, s)| b - zc * s).collect(),
        est.iter().zip(&se).map(|(b, s)| b + zc * s).collect(),
    )
}

/// Ordinal coefficient summary expression (`ps.ordinal_summary`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=inference_summary_output_dtype)]
fn pl_ordinal_summary(inputs: &[Series], kwargs: OrdinalKwargs) -> PolarsResult<Series> {
    ordinal_summary_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn ordinal_predict_output_dtype(
    input_fields: &[Field],
    kwargs: OrdinalKwargs,
) -> PolarsResult<Field> {
    predict_output_dtype_with_prefix(
        input_fields,
        PredictKwargs {
            prefix: kwargs.prefix,
        },
    )
}

/// Public Rust-callable variant of `ps.ordinal_predict`. Refits on the
/// usable rows, then predicts every row with finite features (the offset is
/// not applied to predictions):
///
/// * `kind="mean"`: `Σ_j y_j P(Y = y_j | x)` (`rms::Mean.orm`) with
///   delta-method normal limits at `conf_level`.
/// * `kind="lp"`: the linear predictor `x'β`; `lower`/`upper` NaN.
/// * `kind="quantile"`: the `q`-quantile (`rms::Quantile.orm`) with its
///   pointwise limits.
pub fn ordinal_predict_fit(inputs: &[Series], kwargs: &OrdinalKwargs) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let prefix = &kwargs.prefix;
    let kind = kwargs.kind.to_ascii_lowercase();
    if !["mean", "lp", "quantile"].contains(&kind.as_str()) {
        return Err(polars_err!(ComputeError:
            "ordinal_predict: unknown type \"{}\" (expected \"mean\", \"lp\" or \"quantile\")",
            kwargs.kind));
    }
    let method = parse_ordinal_quantile_method(&kwargs.quantile_method)
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    if kind == "quantile" && !(kwargs.q > 0.0 && kwargs.q < 1.0) {
        return Err(polars_err!(ComputeError:
            "ordinal_predict: q must be in (0, 1), got {}", kwargs.q));
    }
    let Some(f) = ordinal_from_inputs(inputs, kwargs)? else {
        return prediction_nan_output_with_prefix(n, prefix);
    };
    let x = f.data.x_all();
    let (est, lo, hi): (Col<f64>, Col<f64>, Col<f64>) = match kind.as_str() {
        "mean" => {
            let (m, se) = f.fit.predict_mean_with_se(&x);
            let zc = normal_crit(kwargs.conf_level);
            let lo = Col::from_fn(n, |i| m[i] - zc * se[i]);
            let hi = Col::from_fn(n, |i| m[i] + zc * se[i]);
            (m, lo, hi)
        }
        "lp" => {
            let lp = f.fit.linear_predictor(&x);
            (
                lp,
                Col::from_fn(n, |_| f64::NAN),
                Col::from_fn(n, |_| f64::NAN),
            )
        }
        _ if f.fit.intercepts().nrows() > DENSE_VCOV_MAX_INTERCEPTS => {
            // the limits need the dense covariance: the estimate only
            let q = f.fit.predict_quantile(&x, kwargs.q, method);
            (
                q,
                Col::from_fn(n, |_| f64::NAN),
                Col::from_fn(n, |_| f64::NAN),
            )
        }
        _ => f
            .fit
            .predict_quantile_ci(&x, kwargs.q, method, kwargs.conf_level),
    };
    let mask = |c: &Col<f64>| -> Vec<f64> {
        (0..n)
            .map(|i| {
                if f.data.predictable(i) {
                    c[i]
                } else {
                    f64::NAN
                }
            })
            .collect()
    };
    prediction_output_with_prefix(mask(&est), mask(&lo), mask(&hi), prefix)
}

/// Ordinal prediction expression (`ps.ordinal_predict`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=ordinal_predict_output_dtype)]
fn pl_ordinal_predict(inputs: &[Series], kwargs: OrdinalKwargs) -> PolarsResult<Series> {
    ordinal_predict_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn ordinal_predict_proba_output_dtype(
    _input_fields: &[Field],
    kwargs: OrdinalKwargs,
) -> PolarsResult<Field> {
    Ok(class_predict_output_dtype(&kwargs.prefix))
}

/// Public Rust-callable variant of `ps.ordinal_predict_proba`: per row the
/// most probable level's label (`{prefix}_class`) and `P(Y = y_j | x)` for
/// every level in level order (`{prefix}_probabilities`). Rows with a
/// missing feature are null.
pub fn ordinal_predict_proba_fit(
    inputs: &[Series],
    kwargs: &OrdinalKwargs,
) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let Some(f) = ordinal_from_inputs(inputs, kwargs)? else {
        return class_predict_output(n, None, &[], &kwargs.prefix);
    };
    let rows: Vec<usize> = (0..n).filter(|&i| f.data.predictable(i)).collect();
    let p = f.fit.category_probabilities(&f.data.x_rows(&rows));
    class_predict_output(n, Some((&p, &rows)), &f.level_labels(), &kwargs.prefix)
}

/// Ordinal class-probability expression (`ps.ordinal_predict_proba`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=ordinal_predict_proba_output_dtype)]
fn pl_ordinal_predict_proba(inputs: &[Series], kwargs: OrdinalKwargs) -> PolarsResult<Series> {
    ordinal_predict_proba_fit(inputs, &kwargs)
}

/// Output schema of `pl_ordinal_po_test`.
pub fn ordinal_po_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "ordinal_po_test".into(),
        DataType::Struct(vec![
            Field::new("statistic".into(), DataType::Float64),
            Field::new("df".into(), DataType::UInt32),
            Field::new("p_value".into(), DataType::Float64),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.ordinal_po_test`: the score test of
/// proportional odds (parallel slopes, RMS §13.3) for the 0-based feature
/// `columns` (all when empty), on `|columns| (k − 2)` d.f. NaN on failure.
pub fn ordinal_po_test_fit(inputs: &[Series], kwargs: &OrdinalKwargs) -> PolarsResult<Series> {
    let mut out = (f64::NAN, 0u32, f64::NAN);
    if let Some(f) = ordinal_from_inputs(inputs, kwargs)? {
        if let Some(&bad) = kwargs.columns.iter().find(|&&c| c >= f.data.x.len()) {
            return Err(polars_err!(ComputeError:
                "ordinal_po_test: column {} is out of range ({} features)", bad, f.data.x.len()));
        }
        let x = f.data.x_rows(&f.rows);
        let y = f.data.y_rows(&f.rows);
        if let Ok(t) = f.fit.proportional_odds_score_test(&x, &y, &kwargs.columns) {
            out = (t.statistic, t.df as u32, t.p_value);
        }
    }
    let cols = [
        Series::new("statistic".into(), &[out.0]),
        Series::new("df".into(), &[out.1]),
        Series::new("p_value".into(), &[out.2]),
    ];
    StructChunked::from_series("ordinal_po_test".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Proportional-odds score test expression (`ps.ordinal_po_test`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ordinal_po_test_output_dtype)]
fn pl_ordinal_po_test(inputs: &[Series], kwargs: OrdinalKwargs) -> PolarsResult<Series> {
    ordinal_po_test_fit(inputs, &kwargs)
}

// ============================================================================
// Continuation-ratio model
// ============================================================================

/// Named kwargs of the continuation-ratio expressions.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct ContinuationRatioKwargs {
    /// 0-based feature columns whose slope differs by cohort.
    pub cohort_specific: Vec<usize>,
    /// Confidence level of the summary intervals.
    pub conf_level: f64,
    /// A case-weight column follows the outcome.
    pub has_weights: bool,
    /// `continuation_ratio_predict` probabilities: `"prob"` (`P(Y = y_j)`)
    /// or `"conditional"` (`P(Y = y_j | Y >= y_j)`, `k − 1` values).
    pub kind: String,
    /// Output prefix of `continuation_ratio_predict`.
    pub prefix: String,
}

impl Default for ContinuationRatioKwargs {
    fn default() -> Self {
        Self {
            cohort_specific: Vec::new(),
            conf_level: 0.95,
            has_weights: false,
            kind: "prob".to_string(),
            prefix: "continuation_ratio".to_string(),
        }
    }
}

/// A fitted continuation-ratio model plus its rows.
pub(crate) struct CrFitted {
    pub fit: FittedContinuationRatio,
    pub data: ClassRows,
    pub rows: Vec<usize>,
}

impl CrFitted {
    fn level_labels(&self) -> Vec<String> {
        self.fit
            .levels()
            .iter()
            .map(|&l| self.data.y.label(l))
            .collect()
    }
}

/// Coefficient names of a continuation-ratio fit, in the order of
/// `FittedContinuationRatio::coefficients`: `Intercept`, the cohort effects
/// `cohort=y>=<label>` (cohort `y>=<label_2>` onwards; the first cohort,
/// rms's `"all"`, is the reference), `x1..xp`, then for each cohort-specific
/// column `x<j>:cohort=y>=<label>` (cohort fastest), as
/// `lrm(y ~ cohort + x + cohort:x_j)` on `rms::cr.setup` data.
pub fn continuation_ratio_term_names(
    labels: &[String],
    n_features: usize,
    cohort_specific: &[usize],
) -> Vec<String> {
    let k = labels.len();
    let cohorts: Vec<String> = (1..k.saturating_sub(1))
        .map(|c| format!("cohort=y>={}", labels[c]))
        .collect();
    let mut names = vec!["Intercept".to_string()];
    names.extend(cohorts.iter().cloned());
    names.extend((1..=n_features).map(|j| format!("x{j}")));
    for &j in cohort_specific {
        names.extend(cohorts.iter().map(|c| format!("x{}:{c}", j + 1)));
    }
    names
}

fn cr_from_inputs(
    inputs: &[Series],
    kwargs: &ContinuationRatioKwargs,
) -> PolarsResult<Option<CrFitted>> {
    check_conf_level(kwargs.conf_level)?;
    let Ok(data) = class_rows(inputs, kwargs.has_weights, false, false, 0) else {
        return Ok(None);
    };
    if let Some(&bad) = kwargs.cohort_specific.iter().find(|&&c| c >= data.x.len()) {
        return Err(polars_err!(ComputeError:
            "continuation_ratio: cohort_specific column {} is out of range ({} features)",
            bad, data.x.len()));
    }
    let rows = data.rows();
    let mut b = ContinuationRatioRegressor::builder().cohort_specific(&kwargs.cohort_specific);
    let w: Vec<f64>;
    if let Some(wt) = &data.weights {
        w = rows.iter().map(|&i| wt[i]).collect();
        b = b.weights(&w);
    }
    match b.build().fit(&data.x_rows(&rows), &data.y_rows(&rows)) {
        Ok(fit) => Ok(Some(CrFitted { fit, data, rows })),
        Err(_) => Ok(None),
    }
}

/// `(coef, se, z, p)` of a continuation-ratio fit (Wald z, as `lrm`).
fn cr_inference(fit: &FittedContinuationRatio) -> [Vec<f64>; 4] {
    let coef: Vec<f64> = fit.coefficients().iter().copied().collect();
    let v = fit.vcov();
    let se: Vec<f64> = (0..coef.len()).map(|j| v[(j, j)].sqrt()).collect();
    let z: Vec<f64> = coef.iter().zip(&se).map(|(b, s)| b / s).collect();
    let p: Vec<f64> = z.iter().map(|&v| normal_p(v)).collect();
    [coef, se, z, p]
}

const CR_LISTS: &[&str] = &[
    "levels",
    "coefficients",
    "std_errors",
    "z_values",
    "p_values",
];

/// Output schema of `pl_continuation_ratio`.
pub fn continuation_ratio_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![
        Field::new("labels".into(), list_str_dtype()),
        Field::new("terms".into(), list_str_dtype()),
    ];
    fields.extend(
        CR_LISTS
            .iter()
            .map(|n| Field::new((*n).into(), list_f64_dtype())),
    );
    fields.push(Field::new("log_likelihood".into(), DataType::Float64));
    fields.push(Field::new("aic".into(), DataType::Float64));
    for n in ["n_observations", "iterations"] {
        fields.push(Field::new(n.into(), DataType::UInt32));
    }
    fields.push(Field::new("converged".into(), DataType::Boolean));
    Ok(Field::new(
        "continuation_ratio".into(),
        DataType::Struct(fields),
    ))
}

fn cr_output(f: Option<&CrFitted>, kwargs: &ContinuationRatioKwargs) -> PolarsResult<Series> {
    let mut cols: Vec<Series> = Vec::new();
    match f {
        Some(f) => {
            let labels = f.level_labels();
            let [coef, se, z, p] = cr_inference(&f.fit);
            let k = coef.iter().filter(|c| c.is_finite()).count() as f64;
            let ll = f.fit.log_likelihood();
            cols.push(list_str("labels", &labels));
            cols.push(list_str(
                "terms",
                &continuation_ratio_term_names(
                    &labels,
                    f.fit.n_features(),
                    &kwargs.cohort_specific,
                ),
            ));
            let lists: [&[f64]; 5] = [f.fit.levels(), &coef, &se, &z, &p];
            for (n, v) in CR_LISTS.iter().zip(lists) {
                cols.push(list_f64(n, v));
            }
            cols.push(Series::new("log_likelihood".into(), &[ll]));
            cols.push(Series::new("aic".into(), &[-2.0 * ll + 2.0 * k]));
            cols.push(Series::new("n_observations".into(), &[f.rows.len() as u32]));
            cols.push(Series::new(
                "iterations".into(),
                &[f.fit.iterations() as u32],
            ));
            cols.push(Series::new("converged".into(), &[f.fit.converged()]));
        }
        None => {
            cols.push(list_str("labels", &[]));
            cols.push(list_str("terms", &[]));
            for n in CR_LISTS {
                cols.push(list_f64(n, &[]));
            }
            cols.push(Series::new("log_likelihood".into(), &[f64::NAN]));
            cols.push(Series::new("aic".into(), &[f64::NAN]));
            for n in ["n_observations", "iterations"] {
                cols.push(Series::new(n.into(), &[0u32]));
            }
            cols.push(Series::new("converged".into(), &[false]));
        }
    }
    StructChunked::from_series("continuation_ratio".into(), 1, cols.iter())
        .map(|ca| ca.into_series())
}

/// Public Rust-callable variant of `ps.continuation_ratio`. `inputs` are
/// `[y_physical, y_label, weights?, *x]`; the outcome needs at least three
/// levels.
pub fn continuation_ratio_fit(
    inputs: &[Series],
    kwargs: &ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    let f = cr_from_inputs(inputs, kwargs)?;
    cr_output(f.as_ref(), kwargs)
}

/// Continuation-ratio fit expression (`ps.continuation_ratio`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=continuation_ratio_output_dtype)]
fn pl_continuation_ratio(
    inputs: &[Series],
    kwargs: ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    continuation_ratio_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of `ps.continuation_ratio_summary`: one row
/// per coefficient (see [`continuation_ratio_term_names`]) with Wald z
/// inference and normal confidence intervals.
pub fn continuation_ratio_summary_fit(
    inputs: &[Series],
    kwargs: &ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    let Some(f) = cr_from_inputs(inputs, kwargs)? else {
        return inference_summary_nan_output();
    };
    let [coef, se, z, p] = cr_inference(&f.fit);
    let zc = normal_crit(kwargs.conf_level);
    inference_summary_output(
        continuation_ratio_term_names(
            &f.level_labels(),
            f.fit.n_features(),
            &kwargs.cohort_specific,
        ),
        coef.clone(),
        se.clone(),
        z,
        p,
        coef.iter().zip(&se).map(|(b, s)| b - zc * s).collect(),
        coef.iter().zip(&se).map(|(b, s)| b + zc * s).collect(),
    )
}

/// Continuation-ratio coefficient summary (`ps.continuation_ratio_summary`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=inference_summary_output_dtype)]
fn pl_continuation_ratio_summary(
    inputs: &[Series],
    kwargs: ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    continuation_ratio_summary_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn cr_predict_output_dtype(
    _input_fields: &[Field],
    kwargs: ContinuationRatioKwargs,
) -> PolarsResult<Field> {
    Ok(class_predict_output_dtype(&kwargs.prefix))
}

/// Public Rust-callable variant of `ps.continuation_ratio_predict`: per row
/// the most probable level's label and the probabilities
/// (`kind="prob"`: `P(Y = y_j | x)` for every level; `kind="conditional"`:
/// `P(Y = y_j | Y >= y_j, x)` for the first `k − 1` levels).
pub fn continuation_ratio_predict_fit(
    inputs: &[Series],
    kwargs: &ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let kind = kwargs.kind.to_ascii_lowercase();
    if kind != "prob" && kind != "conditional" {
        return Err(polars_err!(ComputeError:
            "continuation_ratio_predict: unknown type \"{}\" (expected \"prob\" or \
             \"conditional\")", kwargs.kind));
    }
    let Some(f) = cr_from_inputs(inputs, kwargs)? else {
        return class_predict_output(n, None, &[], &kwargs.prefix);
    };
    let rows: Vec<usize> = (0..n).filter(|&i| f.data.predictable(i)).collect();
    let x = f.data.x_rows(&rows);
    let labels = f.level_labels();
    let probs = f.fit.category_probabilities(&x);
    let mut out = class_predict_output(n, Some((&probs, &rows)), &labels, &kwargs.prefix)?;
    if kind == "conditional" {
        let cond = f.fit.conditional_probabilities(&x);
        let class = out
            .struct_()?
            .field_by_name(&format!("{}_class", kwargs.prefix))?;
        let lists = class_predict_output(n, Some((&cond, &rows)), &labels, &kwargs.prefix)?;
        let list_s = lists
            .struct_()?
            .field_by_name(&format!("{}_probabilities", kwargs.prefix))?;
        out = StructChunked::from_series(
            format!("{}_predictions", kwargs.prefix).into(),
            n,
            [&class, &list_s].into_iter(),
        )?
        .into_series();
    }
    Ok(out)
}

/// Continuation-ratio prediction expression (`ps.continuation_ratio_predict`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=cr_predict_output_dtype)]
fn pl_continuation_ratio_predict(
    inputs: &[Series],
    kwargs: ContinuationRatioKwargs,
) -> PolarsResult<Series> {
    continuation_ratio_predict_fit(inputs, &kwargs)
}

// ============================================================================
// Multinomial logistic regression
// ============================================================================

/// Named kwargs of the multinomial logistic expressions.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct MultinomialKwargs {
    /// Penalty strength `λ = 1 / C` (0 = unpenalized).
    pub lam: f64,
    /// Elastic-net mixing in `[0, 1]` (0 ridge, 1 lasso).
    pub l1_ratio: f64,
    /// Fit unpenalized intercepts.
    pub with_intercept: bool,
    /// Maximum proximal Newton iterations.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// A sample-weight column follows the outcome.
    pub has_weights: bool,
    /// Output prefix of `multinomial_logistic_predict`.
    pub prefix: String,
}

impl Default for MultinomialKwargs {
    fn default() -> Self {
        Self {
            lam: 1.0,
            l1_ratio: 0.0,
            with_intercept: true,
            max_iter: 100,
            tol: 1e-8,
            has_weights: false,
            prefix: "multinomial".to_string(),
        }
    }
}

/// Validate the multinomial options and build the regressor (without
/// weights).
pub fn multinomial_builder(
    lam: f64,
    l1_ratio: f64,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> Result<anofox_regression::solvers::MultinomialLogisticRegressorBuilder, String> {
    if lam.is_nan() || lam < 0.0 {
        return Err(format!("the penalty (1 / C) must be >= 0, got {lam}"));
    }
    if !(0.0..=1.0).contains(&l1_ratio) {
        return Err(format!("l1_ratio must be in [0, 1], got {l1_ratio}"));
    }
    if max_iter < 1 {
        return Err(format!("max_iter must be >= 1, got {max_iter}"));
    }
    if tol.is_nan() || tol <= 0.0 {
        return Err(format!("tol must be > 0, got {tol}"));
    }
    Ok(MultinomialLogisticRegressor::builder()
        .lambda(lam)
        .l1_ratio(l1_ratio)
        .with_intercept(with_intercept)
        .max_iterations(max_iter)
        .tolerance(tol)
        .error_on_non_convergence(false))
}

/// A fitted multinomial model plus its rows.
pub(crate) struct MultinomialFitted {
    pub fit: FittedMultinomialLogistic,
    pub data: ClassRows,
    pub rows: Vec<usize>,
}

impl MultinomialFitted {
    fn class_labels(&self) -> Vec<String> {
        self.fit
            .classes()
            .iter()
            .map(|&c| self.data.y.label(c))
            .collect()
    }
}

fn multinomial_from_inputs(
    inputs: &[Series],
    kwargs: &MultinomialKwargs,
) -> PolarsResult<Option<MultinomialFitted>> {
    let mut b = multinomial_builder(
        kwargs.lam,
        kwargs.l1_ratio,
        kwargs.with_intercept,
        kwargs.max_iter,
        kwargs.tol,
    )
    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let Ok(data) = class_rows(inputs, kwargs.has_weights, false, false, 1) else {
        return Ok(None);
    };
    let rows = data.rows();
    if let Some(w) = &data.weights {
        b = b.weights(Col::from_fn(rows.len(), |r| w[rows[r]]));
    }
    match b.build().fit(&data.x_rows(&rows), &data.y_rows(&rows)) {
        Ok(fit) => Ok(Some(MultinomialFitted { fit, data, rows })),
        Err(_) => Ok(None),
    }
}

/// Output schema of `pl_multinomial_logistic`.
pub fn multinomial_logistic_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("classes".into(), list_str_dtype()),
        Field::new("class_values".into(), list_f64_dtype()),
        Field::new(
            "coefficients".into(),
            DataType::List(Box::new(list_f64_dtype())),
        ),
        Field::new("intercepts".into(), list_f64_dtype()),
        Field::new("log_likelihood".into(), DataType::Float64),
        Field::new("objective".into(), DataType::Float64),
        Field::new("accuracy".into(), DataType::Float64),
        Field::new("n_observations".into(), DataType::UInt32),
        Field::new("iterations".into(), DataType::UInt32),
        Field::new("converged".into(), DataType::Boolean),
    ];
    Ok(Field::new(
        "multinomial_logistic".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant of `ps.multinomial_logistic`. `inputs` are
/// `[y_physical, y_label, weights?, *x]`. `coefficients` has one row per
/// linear predictor: one row (the log-odds of the second class) for two
/// classes, one per class otherwise (softmax, centred to sum to zero).
pub fn multinomial_logistic_fit(
    inputs: &[Series],
    kwargs: &MultinomialKwargs,
) -> PolarsResult<Series> {
    let f = multinomial_from_inputs(inputs, kwargs)?;
    let mut cols: Vec<Series> = Vec::new();
    match &f {
        Some(f) => {
            let c = f.fit.coefficients();
            let rows: Vec<Vec<f64>> = (0..c.nrows())
                .map(|r| (0..c.ncols()).map(|j| c[(r, j)]).collect())
                .collect();
            let x = f.data.x_rows(&f.rows);
            let y = f.data.y_rows(&f.rows);
            cols.push(list_str("classes", &f.class_labels()));
            cols.push(list_f64("class_values", f.fit.classes()));
            cols.push(crate::expressions::output_types::list_list_f64_field(
                "coefficients",
                &rows,
            ));
            let b: Vec<f64> = f.fit.intercepts().iter().copied().collect();
            cols.push(list_f64("intercepts", &b));
            cols.push(Series::new(
                "log_likelihood".into(),
                &[f.fit.log_likelihood()],
            ));
            cols.push(Series::new("objective".into(), &[f.fit.objective()]));
            cols.push(Series::new("accuracy".into(), &[f.fit.score(&x, &y)]));
            cols.push(Series::new("n_observations".into(), &[f.rows.len() as u32]));
            cols.push(Series::new(
                "iterations".into(),
                &[f.fit.iterations() as u32],
            ));
            cols.push(Series::new("converged".into(), &[f.fit.converged()]));
        }
        None => {
            cols.push(list_str("classes", &[]));
            cols.push(list_f64("class_values", &[]));
            cols.push(crate::expressions::output_types::list_list_f64_field(
                "coefficients",
                &[],
            ));
            cols.push(list_f64("intercepts", &[]));
            for n in ["log_likelihood", "objective", "accuracy"] {
                cols.push(Series::new(n.into(), &[f64::NAN]));
            }
            for n in ["n_observations", "iterations"] {
                cols.push(Series::new(n.into(), &[0u32]));
            }
            cols.push(Series::new("converged".into(), &[false]));
        }
    }
    StructChunked::from_series("multinomial_logistic".into(), 1, cols.iter())
        .map(|ca| ca.into_series())
}

/// Multinomial logistic fit expression (`ps.multinomial_logistic`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=multinomial_logistic_output_dtype)]
fn pl_multinomial_logistic(inputs: &[Series], kwargs: MultinomialKwargs) -> PolarsResult<Series> {
    multinomial_logistic_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn multinomial_predict_output_dtype(
    _input_fields: &[Field],
    kwargs: MultinomialKwargs,
) -> PolarsResult<Field> {
    Ok(class_predict_output_dtype(&kwargs.prefix))
}

/// Public Rust-callable variant of `ps.multinomial_logistic_predict`: per row
/// the predicted class label and the class probabilities (in class order).
pub fn multinomial_logistic_predict_fit(
    inputs: &[Series],
    kwargs: &MultinomialKwargs,
) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let Some(f) = multinomial_from_inputs(inputs, kwargs)? else {
        return class_predict_output(n, None, &[], &kwargs.prefix);
    };
    let rows: Vec<usize> = (0..n).filter(|&i| f.data.predictable(i)).collect();
    let p = f.fit.predict_proba(&f.data.x_rows(&rows));
    class_predict_output(n, Some((&p, &rows)), &f.class_labels(), &kwargs.prefix)
}

/// Multinomial prediction expression (`ps.multinomial_logistic_predict`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=multinomial_predict_output_dtype)]
fn pl_multinomial_logistic_predict(
    inputs: &[Series],
    kwargs: MultinomialKwargs,
) -> PolarsResult<Series> {
    multinomial_logistic_predict_fit(inputs, &kwargs)
}
