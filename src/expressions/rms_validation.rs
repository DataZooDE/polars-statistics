//! rms-style resampling validation: `validate`, `calibrate` (OLS and
//! logistic), `calibrate.cph` (Cox, KM method) and `bootcov`, backed by
//! `anofox_regression::validation`.
//!
//! The resamples are drawn from a seed or replayed from explicit 0-based
//! row indices over the complete cases (to reproduce R's draws).

use anofox_regression::survival::cox::CoxOptions;
use anofox_regression::validation::{
    bootcov, bootstrap_rows, calibrate_cph, calibrate_lrm, calibrate_ols, cluster_bootstrap_rows,
    validate_lrm, validate_ols, Resamples,
};
use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::rms::{complete_cases, fit_xy};

/// How the resamples are drawn.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct ResampleKwargs {
    /// `"boot"`, `"crossvalidation"` or `".632"`.
    pub method: String,
    /// Number of resamples (folds for cross-validation).
    pub b: usize,
    /// Seed of the draws (SplitMix64, not R's generator).
    pub seed: u64,
    /// Explicit bootstrap / .632 samples (0-based complete-case rows).
    pub indices: Option<Vec<Vec<usize>>>,
    /// Explicit permutation for cross-validation.
    pub perm: Option<Vec<usize>>,
}

impl Default for ResampleKwargs {
    fn default() -> Self {
        Self {
            method: "boot".into(),
            b: 40,
            seed: 1,
            indices: None,
            perm: None,
        }
    }
}

fn resamples(r: &ResampleKwargs, n: usize, what: &str) -> PolarsResult<Resamples> {
    let err = |e: String| polars_err!(ComputeError: "{}: {}", what, e);
    let res = match (r.method.as_str(), &r.indices, &r.perm) {
        ("boot", Some(s), _) => Resamples::bootstrap(n, s.clone()),
        ("boot", None, _) => Resamples::bootstrap_seeded(n, r.b, r.seed),
        (".632", Some(s), _) => Resamples::point632(n, s.clone()),
        (".632", None, _) => Resamples::point632_seeded(n, r.b, r.seed),
        ("crossvalidation", _, Some(p)) => Resamples::crossvalidation(p, r.b),
        ("crossvalidation", _, None) => Resamples::crossvalidation_seeded(n, r.b, r.seed),
        (other, _, _) => {
            return Err(err(format!(
                "unknown method '{other}' (expected 'boot', 'crossvalidation' or '.632')"
            )))
        }
    };
    res.map_err(|e| err(e.to_string()))
}

fn binary(y: &Col<f64>, what: &str) -> PolarsResult<()> {
    if (0..y.nrows()).any(|i| y[i] != 0.0 && y[i] != 1.0) {
        return Err(polars_err!(ComputeError: "{}: model='logistic' needs a 0 / 1 response", what));
    }
    Ok(())
}

fn list_f64(name: &str, v: Vec<f64>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

fn list_u32(name: &str, v: Vec<u32>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

fn model_of(model: &str, what: &str) -> PolarsResult<bool> {
    match model.to_ascii_lowercase().as_str() {
        "ols" => Ok(false),
        "logistic" => Ok(true),
        other => Err(polars_err!(
            ComputeError: "{}: unknown model '{}' (expected 'ols' or 'logistic')", what, other
        )),
    }
}

// ============================================================================
// validate
// ============================================================================

/// Kwargs of `pl_rms_validate` and `pl_rms_calibrate`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct RmsValidateKwargs {
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// Resampling.
    #[serde(flatten)]
    pub resample: ResampleKwargs,
    /// `calibrate` only: the predicted values to evaluate at (default: an
    /// rms grid over the predictions).
    pub predy: Option<Vec<f64>>,
}

impl Default for RmsValidateKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            resample: ResampleKwargs::default(),
            predy: None,
        }
    }
}

/// Output dtype of `pl_rms_validate`.
#[cfg(feature = "python")]
fn rms_validate_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields = vec![Field::new("index".into(), list(DataType::String))];
    for f in ["original", "training", "test", "optimism", "corrected"] {
        fields.push(Field::new(f.into(), list(DataType::Float64)));
    }
    fields.push(Field::new("n".into(), list(DataType::UInt32)));
    fields.push(Field::new("failed".into(), DataType::UInt32));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_validate".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_validate`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = design columns. Indexes
/// of rms `validate` (lrm: Dxy, R2, Intercept, Slope, Emax, D, U, Q, B, g,
/// gp; ols: R-square, MSE, g, Intercept, Slope) with their training, test,
/// optimism and optimism-corrected values; `n` is the number of successful
/// resamples per index.
pub fn rms_validate_fit(inputs: &[Series], kwargs: &RmsValidateKwargs) -> PolarsResult<Series> {
    let what = "rms_validate";
    let logistic = model_of(&kwargs.model, what)?;
    let (x, y) = complete_cases(inputs)?;
    let n = x.nrows();
    if logistic {
        binary(&y, what)?;
    }
    let r = resamples(&kwargs.resample, n, what)?;
    let yv: Vec<f64> = (0..n).map(|i| y[i]).collect();
    let t = if logistic {
        validate_lrm(&x, &yv, &r)
    } else {
        validate_ols(&x, &yv, &r)
    }
    .map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let fields = [
        Series::new(
            "index".into(),
            [Series::new("item".into(), t.names.clone())],
        ),
        list_f64("original", t.index_orig.clone()),
        list_f64("training", t.training.clone()),
        list_f64("test", t.test.clone()),
        list_f64("optimism", t.optimism.clone()),
        list_f64("corrected", t.corrected.clone()),
        list_u32("n", t.n.iter().map(|&v| v as u32).collect()),
        Series::new("failed".into(), [t.failed as u32]),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("rms_validate".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `validate`. inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_validate_output_dtype)]
fn pl_rms_validate(inputs: &[Series], kwargs: RmsValidateKwargs) -> PolarsResult<Series> {
    rms_validate_fit(inputs, &kwargs)
}

// ============================================================================
// calibrate
// ============================================================================

/// Output dtype of `pl_rms_calibrate`.
#[cfg(feature = "python")]
fn rms_calibrate_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields: Vec<Field> = [
        "predy",
        "calibrated_orig",
        "calibrated_corrected",
        "optimism",
    ]
    .iter()
    .map(|f| Field::new((*f).into(), list(DataType::Float64)))
    .collect();
    fields.push(Field::new("n".into(), list(DataType::UInt32)));
    for f in [
        "mean_abs_error",
        "mean_squared_error",
        "quantile90_abs_error",
    ] {
        fields.push(Field::new(f.into(), DataType::Float64));
    }
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_calibrate".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_calibrate`.
///
/// Input contract as [`rms_validate_fit`]. The apparent and
/// optimism-corrected calibration curves (rms `calibrate`, `method =
/// "boot"` etc.) at `predy`, with the mean absolute, mean squared and 0.9
/// quantile of the absolute calibration error.
pub fn rms_calibrate_fit(inputs: &[Series], kwargs: &RmsValidateKwargs) -> PolarsResult<Series> {
    let what = "rms_calibrate";
    let logistic = model_of(&kwargs.model, what)?;
    let (x, y) = complete_cases(inputs)?;
    let n = x.nrows();
    if logistic {
        binary(&y, what)?;
    }
    let r = resamples(&kwargs.resample, n, what)?;
    let yv: Vec<f64> = (0..n).map(|i| y[i]).collect();
    let c = if logistic {
        calibrate_lrm(&x, &yv, &r, kwargs.predy.clone())
    } else {
        calibrate_ols(&x, &yv, &r, kwargs.predy.clone())
    }
    .map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let fields = [
        list_f64("predy", c.predy.clone()),
        list_f64("calibrated_orig", c.calibrated_orig.clone()),
        list_f64("calibrated_corrected", c.calibrated_corrected.clone()),
        list_f64("optimism", c.optimism.clone()),
        list_u32("n", c.n.iter().map(|&v| v as u32).collect()),
        Series::new("mean_abs_error".into(), [c.mean_abs_error]),
        Series::new("mean_squared_error".into(), [c.mean_squared_error]),
        Series::new("quantile90_abs_error".into(), [c.quantile90_abs_error]),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("rms_calibrate".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `calibrate`. inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_calibrate_output_dtype)]
fn pl_rms_calibrate(inputs: &[Series], kwargs: RmsValidateKwargs) -> PolarsResult<Series> {
    rms_calibrate_fit(inputs, &kwargs)
}

// ============================================================================
// calibrate.cph
// ============================================================================

/// Kwargs of `pl_rms_calibrate_cph`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct RmsCalibrateCphKwargs {
    /// Time at which survival is calibrated.
    pub u: f64,
    /// Observations per interval of predicted survival.
    pub m: usize,
    /// Explicit interval cuts of predicted survival.
    pub cuts: Option<Vec<f64>>,
    /// Convergence tolerance of the Cox fits (rms `cph`: 1e-4).
    pub eps: f64,
    /// Maximum Newton iterations (rms `cph`: 10).
    pub max_iter: usize,
    /// Resampling.
    #[serde(flatten)]
    pub resample: ResampleKwargs,
}

impl Default for RmsCalibrateCphKwargs {
    fn default() -> Self {
        Self {
            u: f64::NAN,
            m: 50,
            cuts: None,
            eps: 1e-4,
            max_iter: 10,
            resample: ResampleKwargs::default(),
        }
    }
}

/// Output dtype of `pl_rms_calibrate_cph`.
#[cfg(feature = "python")]
fn rms_calibrate_cph_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields: Vec<Field> = [
        "mean_predicted",
        "km",
        "km_corrected",
        "std_err",
        "index_orig",
        "training",
        "test",
        "optimism",
        "corrected",
    ]
    .iter()
    .map(|f| Field::new((*f).into(), list(DataType::Float64)))
    .collect();
    fields.push(Field::new("n".into(), list(DataType::UInt32)));
    fields.push(Field::new("cuts".into(), list(DataType::Float64)));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new(
        "rms_calibrate_cph".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant of `ps.rms_calibrate_cph`.
///
/// Input contract: `inputs[0]` = time, `inputs[1]` = event (0 / 1),
/// `inputs[2..]` = design columns. rms `calibrate.cph(cmethod = "KM")`: per
/// interval of predicted survival at `u`, the mean prediction, the
/// Kaplan–Meier estimate and its optimism-corrected value, with the
/// bootstrap table of the KM − prediction differences.
pub fn rms_calibrate_cph_fit(
    inputs: &[Series],
    kwargs: &RmsCalibrateCphKwargs,
) -> PolarsResult<Series> {
    let what = "rms_calibrate_cph";
    if inputs.len() < 3 {
        return Err(polars_err!(ComputeError: "{}: expected time, event and design columns", what));
    }
    if !(kwargs.u.is_finite() && kwargs.u > 0.0) {
        return Err(polars_err!(ComputeError: "{}: u must be positive, got {}", what, kwargs.u));
    }
    // complete cases over time, event and x (event is treated as a column)
    let mut stacked = vec![inputs[0].clone()];
    stacked.extend_from_slice(&inputs[1..]);
    let (rest, time) = complete_cases(&stacked)?;
    let n = rest.nrows();
    let event: Vec<bool> = (0..n).map(|i| rest[(i, 0)] != 0.0).collect();
    let x = Mat::from_fn(n, rest.ncols() - 1, |i, j| rest[(i, j + 1)]);
    let tv: Vec<f64> = (0..n).map(|i| time[i]).collect();
    let r = resamples(&kwargs.resample, n, what)?;
    let opts = CoxOptions::default()
        .eps(kwargs.eps)
        .max_iter(kwargs.max_iter);
    let c = calibrate_cph(
        &x,
        &tv,
        &event,
        kwargs.u,
        &r,
        kwargs.m,
        kwargs.cuts.clone(),
        &opts,
    )
    .map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    let fields = [
        list_f64("mean_predicted", c.mean_predicted.clone()),
        list_f64("km", c.km.clone()),
        list_f64("km_corrected", c.km_corrected.clone()),
        list_f64("std_err", c.std_err.clone()),
        list_f64("index_orig", c.index_orig.clone()),
        list_f64("training", c.training.clone()),
        list_f64("test", c.test.clone()),
        list_f64("optimism", c.optimism.clone()),
        list_f64("corrected", c.corrected.clone()),
        list_u32("n", c.n.iter().map(|&v| v as u32).collect()),
        list_f64("cuts", c.cuts.clone()),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("rms_calibrate_cph".into(), 1, fields.iter())
        .map(|ca| ca.into_series())
}

/// rms `calibrate.cph`. inputs[0] = time, inputs[1] = event, inputs[2..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_calibrate_cph_output_dtype)]
fn pl_rms_calibrate_cph(inputs: &[Series], kwargs: RmsCalibrateCphKwargs) -> PolarsResult<Series> {
    rms_calibrate_cph_fit(inputs, &kwargs)
}

// ============================================================================
// bootcov
// ============================================================================

/// Kwargs of `pl_rms_bootcov`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct RmsBootcovKwargs {
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// Number of resamples.
    pub b: usize,
    /// Seed of the draws.
    pub seed: u64,
    /// Explicit samples (0-based complete-case rows).
    pub indices: Option<Vec<Vec<usize>>>,
    /// The last input is a cluster code: resample whole clusters.
    pub cluster: bool,
    /// Level of the percentile intervals.
    pub level: f64,
}

impl Default for RmsBootcovKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            b: 200,
            seed: 1,
            indices: None,
            cluster: false,
            level: 0.95,
        }
    }
}

/// Output dtype of `pl_rms_bootcov`.
#[cfg(feature = "python")]
fn rms_bootcov_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields: Vec<Field> = ["coefficients", "boot_mean", "se", "lower", "upper"]
        .iter()
        .map(|f| Field::new((*f).into(), list(DataType::Float64)))
        .collect();
    fields.push(Field::new("vcov".into(), list(list(DataType::Float64))));
    fields.push(Field::new("failed".into(), DataType::UInt32));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_bootcov".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_bootcov`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = design columns, plus a
/// trailing cluster code when `kwargs.cluster`. Refits the model (with an
/// intercept) on every resample: `coefficients` of the full-data fit,
/// `boot_mean`, the bootstrap covariance `vcov` (divisor B − 1), its `se`,
/// and percentile intervals `lower` / `upper`, intercept first.
pub fn rms_bootcov_fit(inputs: &[Series], kwargs: &RmsBootcovKwargs) -> PolarsResult<Series> {
    let what = "rms_bootcov";
    let logistic = model_of(&kwargs.model, what)?;
    if !(kwargs.level > 0.0 && kwargs.level < 1.0) {
        return Err(polars_err!(ComputeError: "{}: level must be in (0, 1)", what));
    }
    let (data, y) = complete_cases(inputs)?;
    let n = data.nrows();
    let p = data.ncols() - usize::from(kwargs.cluster);
    if p == 0 {
        return Err(polars_err!(ComputeError: "{}: expected at least one x column", what));
    }
    if logistic {
        binary(&y, what)?;
    }
    let x = Mat::from_fn(n, p, |i, j| data[(i, j)]);
    let model = if logistic { "logistic" } else { "ols" };
    let samples = match (&kwargs.indices, kwargs.cluster) {
        (Some(s), _) => s.clone(),
        (None, true) => {
            let codes: Vec<usize> = (0..n).map(|i| data[(i, p)] as usize).collect();
            cluster_bootstrap_rows(&codes, kwargs.b, kwargs.seed)
        }
        (None, false) => bootstrap_rows(n, kwargs.b, kwargs.seed),
    };
    if samples.iter().flatten().any(|&r| r >= n) {
        return Err(
            polars_err!(ComputeError: "{}: a sample row is out of range ({} rows)", what, n),
        );
    }
    let refit = |rows: &[usize]| -> Option<Vec<f64>> {
        let xs = Mat::from_fn(rows.len(), p, |i, j| x[(rows[i], j)]);
        let ys = Col::from_fn(rows.len(), |i| y[rows[i]]);
        let f = fit_xy(&xs, &ys, model, what).ok()??;
        let b: Vec<f64> = f.beta.iter().copied().collect();
        b.iter().all(|v| v.is_finite()).then_some(b)
    };
    let full = refit(&(0..n).collect::<Vec<_>>());
    let boot = match &full {
        Some(_) => bootcov(&samples, refit).ok(),
        None => None,
    };
    let (coef, mean, vcov, ci, failed) = match (&full, &boot) {
        (Some(c), Some(b)) => (
            c.clone(),
            b.mean.clone(),
            b.vcov.clone(),
            b.percentile_ci(kwargs.level),
            b.failed as u32,
        ),
        _ => (vec![], vec![], Mat::<f64>::zeros(0, 0), vec![], 0),
    };
    let k = vcov.nrows();
    let rows: Vec<Series> = (0..k)
        .map(|i| {
            Series::new(
                "".into(),
                (0..k).map(|j| vcov[(i, j)]).collect::<Vec<f64>>(),
            )
        })
        .collect();
    let fields = [
        list_f64("coefficients", coef),
        list_f64("boot_mean", mean),
        list_f64("se", (0..k).map(|i| vcov[(i, i)].sqrt()).collect()),
        list_f64("lower", ci.iter().map(|c| c.0).collect()),
        list_f64("upper", ci.iter().map(|c| c.1).collect()),
        Series::new("vcov".into(), [Series::new("item".into(), rows)]),
        Series::new("failed".into(), [failed]),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("rms_bootcov".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `bootcov`. inputs[0] = y, inputs[1..] = design (+ cluster code).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_bootcov_output_dtype)]
fn pl_rms_bootcov(inputs: &[Series], kwargs: RmsBootcovKwargs) -> PolarsResult<Series> {
    rms_bootcov_fit(inputs, &kwargs)
}
