//! Model monitoring with a fitted reference, wrapping `anofox_statistics` (crate 0.10.1)
//! `classification::{IsotonicCalibrator, PlattCalibrator}`, `multivariate::Pca` and
//! `monitoring` (NannyML's CBPE, `DataReconstructionDriftCalculator` and thresholds):
//!
//! - score calibration: `calibrate` (isotonic knots or Platt's `a`, `b`), per row;
//! - principal components: `pca_transform`, `pca_reconstruct`,
//!   `pca_reconstruction_error`, per row;
//! - multivariate drift by PCA reconstruction error: `reconstruction_error` (one chunk)
//!   and `reconstruction_row_errors` (per row);
//! - alert bands from reference values: `threshold_band`;
//! - confidence-based performance estimation: `cbpe_estimate` (one chunk, no labels)
//!   and `realized_performance` (one chunk, with labels).
//!
//! **Fitted reference.** A model is fitted once on reference data by a PyO3 class
//! (`IsotonicCalibrator`, `PlattCalibrator`, `PCA`, `ReconstructionDrift`, `CBPE`). Its
//! fitted state is a handful of plain numbers (upstream exposes public fields and
//! `from_parts`), which travel to the plugin in a serde kwargs struct; the plugin
//! rebuilds the model per call. So `df.group_by("chunk").agg(ps.cbpe_estimate("score",
//! model=cbpe))` estimates every chunk against one shared reference.
//!
//! Matrices (PCA, reconstruction) arrive either as `d` numeric columns or as one
//! `List(f64)` / `Array(f64, d)` column; see [`matrix_rows`]. Data that leaves a result
//! undefined (an empty chunk, a non-finite value) gives NaN or null rather than an
//! error, so one bad group does not fail a `group_by`. Inconsistent fitted parameters
//! (knots of unequal length, a rotation of the wrong shape) are errors.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_statistics::classification::{IsotonicCalibrator, PlattCalibrator};
use anofox_statistics::monitoring::{
    realized_performance, threshold_band, Calibrator, CbpeModel, CbpeSamplingComponents,
    MetricEstimate, ReconstructionModel, ThresholdMethod, ValueLimits,
};
use anofox_statistics::multivariate::Pca;

use crate::expressions::output_types::struct_output;

// =============================================================================
// Matrix input helper (shared with the embedding drift expressions)
// =============================================================================

/// The rows of a matrix given as `d` numeric columns, or as one `List` / `Array` column
/// of numbers (one row per element).
///
/// A null list gives a `None` row; a null value inside a row (or in one of the `d`
/// columns) is read as NaN, so callers decide between dropping and imputing.
///
/// # Errors
/// Columns of different lengths, or a non-numeric column.
pub fn matrix_rows(cols: &[Series]) -> PolarsResult<Vec<Option<Vec<f64>>>> {
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    if cols.len() == 1 && matches!(cols[0].dtype(), DataType::List(_) | DataType::Array(..)) {
        let s = cols[0].cast(&DataType::List(Box::new(DataType::Float64)))?;
        let ca = s.list()?;
        return Ok((0..ca.len())
            .map(|i| {
                ca.get_as_series(i).map(|r| {
                    r.f64()
                        .map(|v| v.iter().map(|x| x.unwrap_or(f64::NAN)).collect())
                        .unwrap_or_default()
                })
            })
            .collect());
    }
    let n = cols[0].len();
    let mut data = Vec::with_capacity(cols.len());
    for c in cols {
        if c.len() != n {
            return Err(polars_err!(
                ComputeError: "matrix columns must have equal length, got {} and {}",
                n,
                c.len()
            ));
        }
        data.push(super::inputs::as_f64(c)?);
    }
    Ok((0..n)
        .map(|i| Some(data.iter().map(|c| c.get(i).unwrap_or(f64::NAN)).collect()))
        .collect())
}

fn f64_field(name: &str, v: f64) -> Series {
    Series::new(name.into(), [v])
}

fn u32_field(name: &str, v: Option<usize>) -> Series {
    Series::new(name.into(), [v.map(|x| x as u32)])
}

fn opt_f64_field(name: &str, v: Option<f64>) -> Series {
    Series::new(name.into(), [v])
}

fn list_f64_dtype() -> DataType {
    DataType::List(Box::new(DataType::Float64))
}

/// A per-row `List(Float64)` column named `name`.
fn list_rows(name: &str, rows: Vec<Option<Vec<f64>>>) -> PolarsResult<Series> {
    let ca: ListChunked = rows
        .into_iter()
        .map(|r| r.map(|v| Series::new("".into(), v)))
        .collect();
    ca.into_series()
        .with_name(name.into())
        .cast(&list_f64_dtype())
}

// =============================================================================
// calibrate (isotonic / Platt)
// =============================================================================

/// Fitted state of a score calibrator, as produced by `IsotonicCalibrator.to_dict()` /
/// `PlattCalibrator.to_dict()`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct CalibratorKwargs {
    /// `"isotonic"` or `"platt"`.
    pub kind: String,
    /// Isotonic knots: increasing scores.
    pub x: Vec<f64>,
    /// Isotonic knots: non-decreasing calibrated probabilities.
    pub y: Vec<f64>,
    /// Platt slope (`p = 1 / (1 + exp(a * s + b))`).
    pub a: f64,
    /// Platt intercept.
    pub b: f64,
}

fn build_calibrator(kind: &str, x: &[f64], y: &[f64], a: f64, b: f64) -> PolarsResult<Calibrator> {
    match kind {
        "isotonic" => IsotonicCalibrator::from_parts(x.to_vec(), y.to_vec())
            .map(Calibrator::Isotonic)
            .map_err(|e| polars_err!(ComputeError: "{}", e)),
        "platt" => {
            if !(a.is_finite() && b.is_finite()) {
                return Err(polars_err!(ComputeError: "Platt a and b must be finite"));
            }
            Ok(Calibrator::Platt(PlattCalibrator { a, b }))
        }
        "none" | "identity" => Ok(Calibrator::Identity),
        other => Err(polars_err!(
            ComputeError: "calibrator kind must be 'isotonic', 'platt' or 'none', got '{}'",
            other
        )),
    }
}

/// Public Rust-callable variant of the `pl_calibrate` expression shim.
///
/// # Input contract
/// `inputs[0]`: scores (numeric). kwargs: see [`CalibratorKwargs`].
///
/// Returns one Float64 per row: the calibrated probability (isotonic: linear
/// interpolation between the knots, clipped to the end knots, as scikit-learn's
/// `IsotonicRegression(out_of_bounds="clip")`; Platt: `1 / (1 + exp(a s + b))`). A null
/// score gives null, NaN gives NaN.
///
/// # Errors
/// An unknown kind, or invalid knots (unequal lengths, decreasing).
pub fn calibrate_fit(inputs: &[Series], kwargs: &CalibratorKwargs) -> PolarsResult<Series> {
    let cal = build_calibrator(&kwargs.kind, &kwargs.x, &kwargs.y, kwargs.a, kwargs.b)?;
    let s = super::inputs::as_f64(&inputs[0])?;
    let out: Float64Chunked = s.iter().map(|v| v.map(|x| cal.calibrate_one(x))).collect();
    Ok(out.with_name(inputs[0].name().clone()).into_series())
}

#[cfg(feature = "python")]
fn float_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        input_fields[0].name().clone(),
        DataType::Float64,
    ))
}

#[cfg(feature = "python")]
fn list_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(input_fields[0].name().clone(), list_f64_dtype()))
}

/// Score calibration expression shim (per row).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=float_output_dtype)]
fn pl_calibrate(inputs: &[Series], kwargs: CalibratorKwargs) -> PolarsResult<Series> {
    calibrate_fit(inputs, &kwargs)
}

// =============================================================================
// PCA: transform / reconstruct / reconstruction error
// =============================================================================

/// Fitted state of a PCA (and of a `ReconstructionDrift`, which is a PCA plus a
/// component count), as produced by `PCA.to_dict()` / `ReconstructionDrift.to_dict()`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct PcaKwargs {
    /// Column means of the reference (length `d`).
    pub center: Vec<f64>,
    /// Column standard deviations, or `None` for an unscaled PCA (length `d`).
    pub scale: Option<Vec<f64>>,
    /// Component standard deviations (length `k`).
    pub sdev: Vec<f64>,
    /// Loadings, `d` rows of `k` values.
    pub rotation: Vec<Vec<f64>>,
    /// Share of the total variance per component (length `k`).
    pub explained_variance_ratio: Vec<f64>,
    /// Components to use (`None` = all `k`).
    pub n_components: Option<usize>,
    /// `ReconstructionDrift` only: replace missing values by the reference means.
    pub impute_nan: bool,
}

impl PcaKwargs {
    /// Rebuild the upstream [`Pca`], checking the shapes so no index can go out of range.
    pub fn to_pca(&self) -> PolarsResult<Pca> {
        let d = self.center.len();
        let k = self.sdev.len();
        let bad = |msg: String| polars_err!(ComputeError: "invalid PCA parameters: {}", msg);
        if d == 0 || k == 0 {
            return Err(bad("empty center or sdev".into()));
        }
        if self.rotation.len() != d || self.rotation.iter().any(|r| r.len() != k) {
            return Err(bad(format!("rotation must be {} rows of {} values", d, k)));
        }
        if self.explained_variance_ratio.len() != k {
            return Err(bad(format!("explained_variance_ratio needs {} values", k)));
        }
        if let Some(s) = &self.scale {
            if s.len() != d {
                return Err(bad(format!("scale needs {} values", d)));
            }
        }
        Ok(Pca {
            center: self.center.clone(),
            scale: self.scale.clone(),
            sdev: self.sdev.clone(),
            rotation: self.rotation.clone(),
            explained_variance_ratio: self.explained_variance_ratio.clone(),
        })
    }

    fn components(&self, pca: &Pca) -> PolarsResult<usize> {
        let k = self.n_components.unwrap_or(pca.n_components());
        if k == 0 || k > pca.n_components() {
            return Err(polars_err!(
                ComputeError: "n_components must be in 1..={}, got {}",
                pca.n_components(),
                k
            ));
        }
        Ok(k)
    }
}

#[derive(Clone, Copy)]
enum PcaMode {
    Transform,
    Reconstruct,
}

fn pca_rows(inputs: &[Series], kwargs: &PcaKwargs, mode: PcaMode) -> PolarsResult<Series> {
    let pca = kwargs.to_pca()?;
    let k = kwargs.components(&pca)?;
    let rows = matrix_rows(inputs)?;
    let out = rows
        .into_iter()
        .map(|row| {
            let row = row?;
            let res = match mode {
                PcaMode::Transform => pca.transform(std::slice::from_ref(&row), k),
                PcaMode::Reconstruct => pca.reconstruct(std::slice::from_ref(&row), k),
            };
            res.ok().and_then(|mut v| v.pop())
        })
        .collect();
    list_rows(inputs[0].name(), out)
}

/// Public Rust-callable variant of the `pl_pca_transform` expression shim.
///
/// # Input contract (shared by `pca_transform_fit`, `pca_reconstruct_fit`,
/// `pca_reconstruction_error_fit`)
/// `inputs`: the `d` feature columns, or one `List(f64)` / `Array(f64, d)` column.
/// kwargs: see [`PcaKwargs`] (`n_components`: the leading components to use).
///
/// Returns one `List(Float64)` per row: the principal component scores
/// (`((x - center) / scale) %*% rotation[, 1:k]`, R `predict.prcomp`). A row with a
/// missing or non-finite value, or of the wrong width, gives null.
///
/// # Errors
/// Inconsistent PCA parameters or `n_components` out of range.
pub fn pca_transform_fit(inputs: &[Series], kwargs: &PcaKwargs) -> PolarsResult<Series> {
    pca_rows(inputs, kwargs, PcaMode::Transform)
}

/// Public Rust-callable variant of the `pl_pca_reconstruct` expression shim (input
/// contract of [`pca_transform_fit`]).
///
/// Returns one `List(Float64)` per row: the row rebuilt from its first `k` components,
/// on the original scale.
pub fn pca_reconstruct_fit(inputs: &[Series], kwargs: &PcaKwargs) -> PolarsResult<Series> {
    pca_rows(inputs, kwargs, PcaMode::Reconstruct)
}

/// Public Rust-callable variant of the `pl_pca_reconstruction_error` expression shim
/// (input contract of [`pca_transform_fit`]).
///
/// Returns one Float64 per row: the Euclidean distance between the standardised row and
/// its reconstruction from `k` components. Invalid rows give null.
pub fn pca_reconstruction_error_fit(inputs: &[Series], kwargs: &PcaKwargs) -> PolarsResult<Series> {
    let pca = kwargs.to_pca()?;
    let k = kwargs.components(&pca)?;
    let out: Float64Chunked = matrix_rows(inputs)?
        .into_iter()
        .map(|row| {
            let row = row?;
            pca.reconstruction_error(std::slice::from_ref(&row), k)
                .ok()
                .map(|v| v[0])
        })
        .collect();
    Ok(out.with_name(inputs[0].name().clone()).into_series())
}

/// PCA scores expression shim (per row).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=list_output_dtype)]
fn pl_pca_transform(inputs: &[Series], kwargs: PcaKwargs) -> PolarsResult<Series> {
    pca_transform_fit(inputs, &kwargs)
}

/// PCA reconstruction expression shim (per row).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=list_output_dtype)]
fn pl_pca_reconstruct(inputs: &[Series], kwargs: PcaKwargs) -> PolarsResult<Series> {
    pca_reconstruct_fit(inputs, &kwargs)
}

/// PCA reconstruction error expression shim (per row).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=float_output_dtype)]
fn pl_pca_reconstruction_error(inputs: &[Series], kwargs: PcaKwargs) -> PolarsResult<Series> {
    pca_reconstruction_error_fit(inputs, &kwargs)
}

// =============================================================================
// Reconstruction drift: chunk error and row errors
// =============================================================================

fn reconstruction_model(kwargs: &PcaKwargs) -> PolarsResult<ReconstructionModel> {
    let pca = kwargs.to_pca()?;
    let k = kwargs.components(&pca)?;
    ReconstructionModel::from_parts(pca, k, kwargs.impute_nan)
        .map_err(|e| polars_err!(ComputeError: "{}", e))
}

#[cfg(feature = "python")]
fn reconstruction_error_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n".into(), DataType::UInt32)];
    for name in [
        "value",
        "std",
        "sampling_error",
        "lower_confidence",
        "upper_confidence",
    ] {
        fields.push(Field::new(name.into(), DataType::Float64));
    }
    Ok(Field::new(
        "reconstruction_error".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant of the `pl_reconstruction_error` expression shim.
///
/// # Input contract
/// `inputs`: the `d` feature columns, or one `List(f64)` / `Array(f64, d)` column (one
/// chunk). Missing values are imputed with the reference means when
/// `kwargs.impute_nan`; null list rows are dropped. kwargs: see [`PcaKwargs`]
/// (`n_components` is the fitted component count).
///
/// Returns struct{n, value, std, sampling_error, lower_confidence, upper_confidence}:
/// NannyML's `DataReconstructionDriftCalculator` chunk result (mean row error, its
/// sample standard deviation, `std / sqrt(n)`, and `value -/+ 3 sampling_error`, the
/// lower bound clipped at 0). Invalid data gives NaN and a null `n`.
///
/// # Errors
/// Inconsistent model parameters.
pub fn reconstruction_error_fit(inputs: &[Series], kwargs: &PcaKwargs) -> PolarsResult<Series> {
    let model = reconstruction_model(kwargs)?;
    let rows: Vec<Vec<f64>> = matrix_rows(inputs)?.into_iter().flatten().collect();
    let (n, vals) = match model.chunk_error(&rows) {
        Ok(c) => (
            Some(c.n),
            [
                c.value,
                c.std,
                c.sampling_error,
                c.lower_confidence,
                c.upper_confidence,
            ],
        ),
        Err(_) => (None, [f64::NAN; 5]),
    };
    struct_output(
        "reconstruction_error",
        &[
            u32_field("n", n),
            f64_field("value", vals[0]),
            f64_field("std", vals[1]),
            f64_field("sampling_error", vals[2]),
            f64_field("lower_confidence", vals[3]),
            f64_field("upper_confidence", vals[4]),
        ],
    )
}

/// Reconstruction drift chunk expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=reconstruction_error_output_dtype)]
fn pl_reconstruction_error(inputs: &[Series], kwargs: PcaKwargs) -> PolarsResult<Series> {
    reconstruction_error_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of the `pl_reconstruction_row_errors` expression shim
/// (input contract of [`reconstruction_error_fit`]).
///
/// Returns one Float64 per row: the row's reconstruction error after imputation. A null
/// list row, or a row the model cannot score (a missing value without imputation, an
/// infinite value), gives null.
pub fn reconstruction_row_errors_fit(
    inputs: &[Series],
    kwargs: &PcaKwargs,
) -> PolarsResult<Series> {
    let model = reconstruction_model(kwargs)?;
    let out: Float64Chunked = matrix_rows(inputs)?
        .into_iter()
        .map(|row| {
            let row = row?;
            model
                .row_errors(std::slice::from_ref(&row))
                .ok()
                .map(|v| v[0])
        })
        .collect();
    Ok(out.with_name(inputs[0].name().clone()).into_series())
}

/// Reconstruction drift row errors expression shim (per row).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=float_output_dtype)]
fn pl_reconstruction_row_errors(inputs: &[Series], kwargs: PcaKwargs) -> PolarsResult<Series> {
    reconstruction_row_errors_fit(inputs, &kwargs)
}

// =============================================================================
// threshold_band
// =============================================================================

/// Options of [`threshold_band_fit`].
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ThresholdKwargs {
    /// `"std"` (mean -/+ k standard deviations, NannyML's default), `"constant"` (the
    /// bounds themselves) or `"relative"` (mean -/+ share of |mean|).
    pub method: String,
    /// Lower multiplier / bound / share (`None`: no lower bound).
    pub lower: Option<f64>,
    /// Upper multiplier / bound / share (`None`: no upper bound).
    pub upper: Option<f64>,
    /// Value limit for the lower bound (e.g. 0 for a metric in [0, 1]).
    pub clamp_lower: Option<f64>,
    /// Value limit for the upper bound (e.g. 1 for a metric in [0, 1]).
    pub clamp_upper: Option<f64>,
    /// A bound beyond its limit becomes `None` instead of the limit.
    pub override_with_none: bool,
}

/// Parse the threshold method and limits of [`ThresholdKwargs`].
///
/// # Errors
/// An unknown method name.
pub fn threshold_parts(kwargs: &ThresholdKwargs) -> PolarsResult<(ThresholdMethod, ValueLimits)> {
    let (lower, upper) = (kwargs.lower, kwargs.upper);
    let method = match kwargs.method.as_str() {
        "" | "std" | "standard_deviation" => ThresholdMethod::StandardDeviation { lower, upper },
        "constant" => ThresholdMethod::Constant { lower, upper },
        "relative" => ThresholdMethod::Relative { lower, upper },
        other => {
            return Err(polars_err!(
                ComputeError: "threshold method must be 'std', 'constant' or 'relative', got '{}'",
                other
            ))
        }
    };
    let limits = ValueLimits {
        lower: kwargs.clamp_lower,
        upper: kwargs.clamp_upper,
        override_with_none: kwargs.override_with_none,
    };
    Ok((method, limits))
}

#[cfg(feature = "python")]
fn threshold_band_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "threshold_band".into(),
        DataType::Struct(vec![
            Field::new("lower".into(), DataType::Float64),
            Field::new("upper".into(), DataType::Float64),
        ]),
    ))
}

/// Public Rust-callable variant of the `pl_threshold_band` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference values, typically one metric value per reference chunk
/// (numeric; nulls dropped, NaN ignored as in NannyML). kwargs: see [`ThresholdKwargs`].
///
/// Returns struct{lower, upper}: NannyML's alert thresholds. `"std"` uses the
/// population standard deviation (`np.std`). A bound beyond its value limit is replaced
/// by the limit (or by null with `override_with_none`). A missing bound is null; no
/// usable reference values give nulls.
///
/// # Errors
/// An unknown method, a negative or non-finite multiplier, or constant bounds with
/// `lower >= upper`.
pub fn threshold_band_fit(inputs: &[Series], kwargs: &ThresholdKwargs) -> PolarsResult<Series> {
    let (method, limits) = threshold_parts(kwargs)?;
    let values: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .iter()
        .flatten()
        .collect();
    let band = match threshold_band(&values, &method, &limits) {
        Ok(b) => Some(b),
        Err(e) => {
            // parameter errors are the caller's; data errors give nulls
            let check = threshold_band(&[0.0], &method, &limits);
            if check.is_err() {
                return Err(polars_err!(ComputeError: "{}", e));
            }
            None
        }
    };
    struct_output(
        "threshold_band",
        &[
            opt_f64_field("lower", band.and_then(|b| b.lower)),
            opt_f64_field("upper", band.and_then(|b| b.upper)),
        ],
    )
}

/// Threshold band expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=threshold_band_output_dtype)]
fn pl_threshold_band(inputs: &[Series], kwargs: ThresholdKwargs) -> PolarsResult<Series> {
    threshold_band_fit(inputs, &kwargs)
}

// =============================================================================
// CBPE estimate and realized performance
// =============================================================================

/// The ten CBPE metrics, in output order.
pub const CBPE_METRICS: [&str; 10] = [
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
];

/// The 15 reference sampling components of a CBPE model (NannyML's per-metric
/// standard deviations and population fractions).
#[derive(Deserialize, Clone, Copy, Debug, Default)]
#[serde(default)]
pub struct CbpeSamplingKwargs {
    pub accuracy_std: f64,
    pub precision_std: f64,
    pub precision_fraction: f64,
    pub recall_std: f64,
    pub recall_fraction: f64,
    pub specificity_std: f64,
    pub specificity_fraction: f64,
    pub f1_std: f64,
    pub f1_fraction: f64,
    pub roc_auc_std: f64,
    pub roc_auc_fraction: f64,
    pub true_positive_std: f64,
    pub false_positive_std: f64,
    pub false_negative_std: f64,
    pub true_negative_std: f64,
}

impl From<CbpeSamplingKwargs> for CbpeSamplingComponents {
    fn from(s: CbpeSamplingKwargs) -> Self {
        CbpeSamplingComponents {
            accuracy_std: s.accuracy_std,
            precision_std: s.precision_std,
            precision_fraction: s.precision_fraction,
            recall_std: s.recall_std,
            recall_fraction: s.recall_fraction,
            specificity_std: s.specificity_std,
            specificity_fraction: s.specificity_fraction,
            f1_std: s.f1_std,
            f1_fraction: s.f1_fraction,
            roc_auc_std: s.roc_auc_std,
            roc_auc_fraction: s.roc_auc_fraction,
            true_positive_std: s.true_positive_std,
            false_positive_std: s.false_positive_std,
            false_negative_std: s.false_negative_std,
            true_negative_std: s.true_negative_std,
        }
    }
}

/// Fitted state of a CBPE model, as produced by `CBPE.to_dict()`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct CbpeKwargs {
    /// `"isotonic"`, `"platt"` or `"none"`.
    pub calibration: String,
    /// Isotonic knots (scores), when `calibration == "isotonic"`.
    pub isotonic_x: Vec<f64>,
    /// Isotonic knots (probabilities).
    pub isotonic_y: Vec<f64>,
    /// Platt slope, when `calibration == "platt"`.
    pub platt_a: f64,
    /// Platt intercept.
    pub platt_b: f64,
    /// Decision threshold on the score (`prediction = score >= threshold`).
    pub threshold: f64,
    /// Reference sampling components.
    pub sampling: CbpeSamplingKwargs,
    /// `inputs[1]` holds the model's predicted labels.
    pub has_predictions: bool,
}

impl CbpeKwargs {
    /// Rebuild the upstream [`CbpeModel`] with `CbpeModel::from_parts`.
    ///
    /// # Errors
    /// An unknown calibration, invalid isotonic knots or a non-finite threshold.
    pub fn to_model(&self) -> PolarsResult<CbpeModel> {
        if !self.threshold.is_finite() {
            return Err(polars_err!(ComputeError: "CBPE threshold must be finite"));
        }
        let cal = build_calibrator(
            &self.calibration,
            &self.isotonic_x,
            &self.isotonic_y,
            self.platt_a,
            self.platt_b,
        )?;
        Ok(CbpeModel::from_parts(
            cal,
            self.threshold,
            self.sampling.into(),
        ))
    }
}

/// Score and boolean columns with the rows dropped where any is null (or the score is
/// NaN).
fn scores_and_flags(inputs: &[Series]) -> PolarsResult<(Vec<f64>, Vec<Vec<bool>>)> {
    let scores = super::inputs::as_f64(&inputs[0])?;
    let flags: Vec<BooleanChunked> = inputs[1..]
        .iter()
        .map(|s| {
            s.cast(&DataType::Boolean)
                .and_then(|b| Ok(b.bool()?.clone()))
        })
        .collect::<PolarsResult<_>>()?;
    let mut s_out = Vec::with_capacity(scores.len());
    let mut f_out: Vec<Vec<bool>> = vec![Vec::with_capacity(scores.len()); flags.len()];
    for i in 0..scores.len() {
        let Some(s) = scores.get(i).filter(|v| !v.is_nan()) else {
            continue;
        };
        let row: Option<Vec<bool>> = flags.iter().map(|f| f.get(i)).collect();
        let Some(row) = row else { continue };
        s_out.push(s);
        for (out, v) in f_out.iter_mut().zip(row) {
            out.push(v);
        }
    }
    Ok((s_out, f_out))
}

#[cfg(feature = "python")]
fn cbpe_estimate_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n".into(), DataType::UInt32)];
    for m in CBPE_METRICS {
        for part in [
            "value",
            "sampling_error",
            "lower_confidence",
            "upper_confidence",
        ] {
            fields.push(Field::new(format!("{m}_{part}").into(), DataType::Float64));
        }
    }
    Ok(Field::new("cbpe_estimate".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of the `pl_cbpe_estimate` expression shim.
///
/// # Input contract
/// `inputs[0]`: the model scores of one chunk (numeric). `inputs[1]` (when
/// `kwargs.has_predictions`): the model's predicted labels (bool or 0/1). Rows with a
/// null (or a NaN score) are dropped. kwargs: see [`CbpeKwargs`].
///
/// Returns a flat struct: `n`, then for each metric of [`CBPE_METRICS`]
/// `<metric>_value`, `<metric>_sampling_error`, `<metric>_lower_confidence`,
/// `<metric>_upper_confidence` (NannyML 0.13.1 CBPE: expected confusion matrix from the
/// calibrated probabilities, sampling error from the reference components, bounds
/// `value -/+ 3 sampling_error` clipped to [0, 1] for rates and [0, inf) for counts).
/// An empty chunk gives NaN and a null `n`.
///
/// # Errors
/// Invalid model parameters.
pub fn cbpe_estimate_fit(inputs: &[Series], kwargs: &CbpeKwargs) -> PolarsResult<Series> {
    let model = kwargs.to_model()?;
    let used = if kwargs.has_predictions { 2 } else { 1 };
    let (scores, flags) = scores_and_flags(&inputs[..used.min(inputs.len())])?;
    let est = if kwargs.has_predictions {
        let preds = flags.first().cloned().unwrap_or_default();
        model.estimate_with_predictions(&scores, &preds)
    } else {
        model.estimate(&scores)
    };
    let mut fields = Vec::with_capacity(41);
    match est {
        Ok(e) => {
            fields.push(u32_field("n", Some(e.n)));
            let all: [MetricEstimate; 10] = [
                e.roc_auc,
                e.f1,
                e.precision,
                e.recall,
                e.specificity,
                e.accuracy,
                e.true_positive,
                e.false_positive,
                e.false_negative,
                e.true_negative,
            ];
            for (m, v) in CBPE_METRICS.iter().zip(all) {
                fields.push(f64_field(&format!("{m}_value"), v.value));
                fields.push(f64_field(&format!("{m}_sampling_error"), v.sampling_error));
                fields.push(f64_field(
                    &format!("{m}_lower_confidence"),
                    v.lower_confidence,
                ));
                fields.push(f64_field(
                    &format!("{m}_upper_confidence"),
                    v.upper_confidence,
                ));
            }
        }
        Err(_) => {
            fields.push(u32_field("n", None));
            for m in CBPE_METRICS {
                for part in [
                    "value",
                    "sampling_error",
                    "lower_confidence",
                    "upper_confidence",
                ] {
                    fields.push(f64_field(&format!("{m}_{part}"), f64::NAN));
                }
            }
        }
    }
    struct_output("cbpe_estimate", &fields)
}

/// CBPE chunk estimate expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=cbpe_estimate_output_dtype)]
fn pl_cbpe_estimate(inputs: &[Series], kwargs: CbpeKwargs) -> PolarsResult<Series> {
    cbpe_estimate_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn realized_performance_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n".into(), DataType::UInt32)];
    for m in CBPE_METRICS {
        fields.push(Field::new(m.into(), DataType::Float64));
    }
    Ok(Field::new(
        "realized_performance".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant of the `pl_realized_performance` expression shim.
///
/// # Input contract
/// `inputs[0]`: scores (numeric), `inputs[1]`: predicted labels, `inputs[2]`: true
/// labels (bool or 0/1). Rows with a null (or a NaN score) are dropped.
///
/// Returns struct{n, roc_auc, f1, precision, recall, specificity, accuracy,
/// true_positive, false_positive, false_negative, true_negative}: NannyML's realized
/// performance of a labelled chunk (NaN where a metric is undefined, e.g. one class
/// only). An empty chunk gives NaN and a null `n`.
pub fn realized_performance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (scores, flags) = scores_and_flags(&inputs[..3])?;
    let mut fields = Vec::with_capacity(11);
    match realized_performance(&scores, &flags[0], &flags[1]) {
        Ok(r) => {
            fields.push(u32_field("n", Some(r.n)));
            let vals = [
                r.roc_auc,
                r.f1,
                r.precision,
                r.recall,
                r.specificity,
                r.accuracy,
                r.true_positive,
                r.false_positive,
                r.false_negative,
                r.true_negative,
            ];
            for (m, v) in CBPE_METRICS.iter().zip(vals) {
                fields.push(f64_field(m, v));
            }
        }
        Err(_) => {
            fields.push(u32_field("n", None));
            for m in CBPE_METRICS {
                fields.push(f64_field(m, f64::NAN));
            }
        }
    }
    struct_output("realized_performance", &fields)
}

/// Realized performance expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=realized_performance_output_dtype)]
fn pl_realized_performance(inputs: &[Series]) -> PolarsResult<Series> {
    realized_performance_fit(inputs)
}
