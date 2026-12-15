//! PyO3 wrapper for confidence-based performance estimation
//! (`anofox_statistics::monitoring::{fit_reference, CbpeModel}`).

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::classification::IsotonicCalibrator;
use anofox_statistics::monitoring::{
    fit_reference, fit_reference_with_predictions, realized_performance, Calibrator,
    CbpeCalibration, CbpeEstimate, CbpeModel, CbpeOptions, CbpeSamplingComponents,
    RealizedPerformance,
};

use crate::pymodels::monitoring_common::{
    check_fitted_dict, item, np1, opt_item, value_err, vec_bool, vec_f64,
};

const METRICS: [&str; 10] = [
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

const SAMPLING: [&str; 15] = [
    "accuracy_std",
    "precision_std",
    "precision_fraction",
    "recall_std",
    "recall_fraction",
    "specificity_std",
    "specificity_fraction",
    "f1_std",
    "f1_fraction",
    "roc_auc_std",
    "roc_auc_fraction",
    "true_positive_std",
    "false_positive_std",
    "false_negative_std",
    "true_negative_std",
];

fn sampling_values(s: &CbpeSamplingComponents) -> [f64; 15] {
    [
        s.accuracy_std,
        s.precision_std,
        s.precision_fraction,
        s.recall_std,
        s.recall_fraction,
        s.specificity_std,
        s.specificity_fraction,
        s.f1_std,
        s.f1_fraction,
        s.roc_auc_std,
        s.roc_auc_fraction,
        s.true_positive_std,
        s.false_positive_std,
        s.false_negative_std,
        s.true_negative_std,
    ]
}

fn sampling_from(v: &[f64; 15]) -> CbpeSamplingComponents {
    CbpeSamplingComponents {
        accuracy_std: v[0],
        precision_std: v[1],
        precision_fraction: v[2],
        recall_std: v[3],
        recall_fraction: v[4],
        specificity_std: v[5],
        specificity_fraction: v[6],
        f1_std: v[7],
        f1_fraction: v[8],
        roc_auc_std: v[9],
        roc_auc_fraction: v[10],
        true_positive_std: v[11],
        false_positive_std: v[12],
        false_negative_std: v[13],
        true_negative_std: v[14],
    }
}

fn estimate_dict<'py>(py: Python<'py>, e: &CbpeEstimate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n", e.n)?;
    let all = [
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
    for (m, v) in METRICS.iter().zip(all) {
        d.set_item(format!("{m}_value"), v.value)?;
        d.set_item(format!("{m}_sampling_error"), v.sampling_error)?;
        d.set_item(format!("{m}_lower_confidence"), v.lower_confidence)?;
        d.set_item(format!("{m}_upper_confidence"), v.upper_confidence)?;
    }
    Ok(d)
}

fn realized_dict<'py>(py: Python<'py>, r: &RealizedPerformance) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n", r.n)?;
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
    for (m, v) in METRICS.iter().zip(vals) {
        d.set_item(*m, v)?;
    }
    Ok(d)
}

fn parse_calibration(name: &str) -> PyResult<CbpeCalibration> {
    match name {
        "isotonic" => Ok(CbpeCalibration::Isotonic),
        "platt" => Ok(CbpeCalibration::Platt),
        "none" => Ok(CbpeCalibration::None),
        other => Err(value_err(format!(
            "calibration must be 'isotonic', 'platt' or 'none', got '{other}'"
        ))),
    }
}

/// Confidence-based performance estimation of a binary classifier (NannyML's CBPE).
///
/// ``fit`` calibrates the scores on a labelled reference period and records 15
/// sampling components (per-metric standard deviations and population fractions).
/// ``estimate`` then predicts, for an unlabelled chunk, the expected confusion matrix
/// from the calibrated probabilities and from it ROC AUC, F1, precision, recall,
/// specificity, accuracy and the four confusion counts, each with a sampling error and
/// a band ``value -/+ 3 sampling_error`` (clipped to [0, 1] for rates). Validated
/// against NannyML 0.13.1.
///
/// The fitted state is plain numbers: ``to_dict()`` / ``from_dict()`` persist it, and
/// ``df.group_by("chunk").agg(ps.cbpe_estimate("score", model=cbpe))`` estimates every
/// chunk against one reference inside Polars.
///
/// Parameters
/// ----------
/// calibration : {"isotonic", "platt", "none"}, default "isotonic"
///     How the reference scores are calibrated to probabilities (NannyML uses
///     isotonic).
/// threshold : float, default 0.5
///     Decision threshold: the predicted label is ``score >= threshold`` when no
///     predictions are given.
///
/// Examples
/// --------
/// >>> from polars_statistics import CBPE
/// >>> cbpe = CBPE().fit(ref_scores, ref_labels)
/// >>> cbpe.estimate(chunk_scores)["roc_auc_value"]
#[pyclass(name = "CBPE")]
pub struct PyCBPE {
    calibration: CbpeCalibration,
    threshold: f64,
    fitted: Option<CbpeModel>,
}

impl PyCBPE {
    fn model(&self) -> PyResult<&CbpeModel> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("CBPE"))
    }
}

#[pymethods]
impl PyCBPE {
    /// Create an unfitted CBPE estimator.
    #[new]
    #[pyo3(signature = (calibration="isotonic", threshold=0.5))]
    fn new(calibration: &str, threshold: f64) -> PyResult<Self> {
        if !threshold.is_finite() {
            return Err(value_err("threshold must be finite"));
        }
        Ok(Self {
            calibration: parse_calibration(calibration)?,
            threshold,
            fitted: None,
        })
    }

    /// Fit on a labelled reference period.
    ///
    /// Parameters
    /// ----------
    /// scores : array-like of shape (n_samples,)
    ///     Model scores (probability of the positive class, finite).
    /// labels : array-like of shape (n_samples,)
    ///     True labels (bool or 0/1); both classes must occur.
    /// predictions : array-like of shape (n_samples,), optional
    ///     The model's predicted labels, when they are not ``score >= threshold``.
    ///
    /// Returns
    /// -------
    /// self
    #[pyo3(signature = (scores, labels, predictions=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        scores: &Bound<'py, PyAny>,
        labels: &Bound<'py, PyAny>,
        predictions: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let s = vec_f64("scores", scores)?;
        let l = vec_bool("labels", labels)?;
        let model = match predictions {
            None => fit_reference(
                &s,
                &l,
                &CbpeOptions {
                    calibration: slf.calibration,
                    threshold: slf.threshold,
                },
            ),
            Some(p) => {
                let p = vec_bool("predictions", p)?;
                fit_reference_with_predictions(&s, &p, &l, slf.calibration).map(|mut m| {
                    m.threshold = slf.threshold;
                    m
                })
            }
        }
        .map_err(value_err)?;
        slf.fitted = Some(model);
        Ok(slf)
    }

    /// Estimated performance of one unlabelled chunk.
    ///
    /// Returns a dict with ``n`` and, for each metric (``roc_auc``, ``f1``,
    /// ``precision``, ``recall``, ``specificity``, ``accuracy``, ``true_positive``,
    /// ``false_positive``, ``false_negative``, ``true_negative``), the keys
    /// ``<metric>_value``, ``<metric>_sampling_error``, ``<metric>_lower_confidence``
    /// and ``<metric>_upper_confidence``.
    #[pyo3(signature = (scores, predictions=None))]
    fn estimate<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
        predictions: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = vec_f64("scores", scores)?;
        let m = self.model()?;
        let e = match predictions {
            None => m.estimate(&s),
            Some(p) => m.estimate_with_predictions(&s, &vec_bool("predictions", p)?),
        }
        .map_err(value_err)?;
        estimate_dict(py, &e)
    }

    /// Realized performance of a labelled chunk (the same metrics without sampling
    /// errors; NaN where a metric is undefined).
    #[pyo3(signature = (scores, labels, predictions=None))]
    fn realized<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
        labels: &Bound<'py, PyAny>,
        predictions: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = vec_f64("scores", scores)?;
        let l = vec_bool("labels", labels)?;
        let m = self.model()?;
        let r = match predictions {
            None => m.realized(&s, &l),
            Some(p) => realized_performance(&s, &vec_bool("predictions", p)?, &l),
        }
        .map_err(value_err)?;
        realized_dict(py, &r)
    }

    /// Calibrated probabilities of ``scores``.
    fn calibrate<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = vec_f64("scores", scores)?;
        Ok(np1(py, &self.model()?.calibrator.calibrate(&s)))
    }

    /// Whether the estimator has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Calibration method: ``"isotonic"``, ``"platt"`` or ``"none"``.
    #[getter]
    fn calibration(&self) -> String {
        match self.fitted.as_ref().map(|m| &m.calibrator) {
            Some(Calibrator::Isotonic(_)) => "isotonic",
            Some(Calibrator::Platt(_)) => "platt",
            Some(Calibrator::Identity) => "none",
            None => match self.calibration {
                CbpeCalibration::Isotonic => "isotonic",
                CbpeCalibration::Platt => "platt",
                CbpeCalibration::None => "none",
            },
        }
        .to_string()
    }

    /// Decision threshold on the score.
    #[getter]
    fn threshold(&self) -> f64 {
        self.fitted.as_ref().map_or(self.threshold, |m| m.threshold)
    }

    /// Isotonic calibration knots (scores), ``None`` for other calibrations.
    #[getter]
    fn isotonic_x<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        Ok(match &self.model()?.calibrator {
            Calibrator::Isotonic(c) => Some(np1(py, &c.x)),
            _ => None,
        })
    }

    /// Isotonic calibration knots (probabilities), ``None`` for other calibrations.
    #[getter]
    fn isotonic_y<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        Ok(match &self.model()?.calibrator {
            Calibrator::Isotonic(c) => Some(np1(py, &c.y)),
            _ => None,
        })
    }

    /// Platt slope ``a``, ``None`` for other calibrations.
    #[getter]
    fn platt_a(&self) -> PyResult<Option<f64>> {
        Ok(match &self.model()?.calibrator {
            Calibrator::Platt(c) => Some(c.a),
            _ => None,
        })
    }

    /// Platt intercept ``b``, ``None`` for other calibrations.
    #[getter]
    fn platt_b(&self) -> PyResult<Option<f64>> {
        Ok(match &self.model()?.calibrator {
            Calibrator::Platt(c) => Some(c.b),
            _ => None,
        })
    }

    /// The 15 reference sampling components (NannyML's per-metric standard deviations
    /// and population fractions), as a dict.
    #[getter]
    fn sampling<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in SAMPLING
            .iter()
            .zip(sampling_values(&self.model()?.sampling))
        {
            d.set_item(*k, v)?;
        }
        Ok(d)
    }

    /// Rebuild a fitted estimator from ``to_dict()`` output (keys ``calibration``,
    /// ``threshold``, ``isotonic_x`` / ``isotonic_y`` or ``platt_a`` / ``platt_b``,
    /// ``sampling``).
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        check_fitted_dict("CBPE", d)?;
        let calibration: String = item(d, "calibration")?.extract()?;
        let threshold: f64 = item(d, "threshold")?.extract()?;
        if !threshold.is_finite() {
            return Err(value_err("threshold must be finite"));
        }
        let kind = parse_calibration(&calibration)?;
        let calibrator = match kind {
            CbpeCalibration::Isotonic => {
                let x = vec_f64("isotonic_x", &item(d, "isotonic_x")?)?;
                let y = vec_f64("isotonic_y", &item(d, "isotonic_y")?)?;
                Calibrator::Isotonic(IsotonicCalibrator::from_parts(x, y).map_err(value_err)?)
            }
            CbpeCalibration::Platt => {
                let a: f64 = item(d, "platt_a")?.extract()?;
                let b: f64 = item(d, "platt_b")?.extract()?;
                if !(a.is_finite() && b.is_finite()) {
                    return Err(value_err("platt_a and platt_b must be finite"));
                }
                Calibrator::Platt(anofox_statistics::classification::PlattCalibrator { a, b })
            }
            CbpeCalibration::None => Calibrator::Identity,
        };
        let s = item(d, "sampling")?;
        let s = s.cast::<PyDict>()?;
        let mut vals = [0.0; 15];
        for (v, k) in vals.iter_mut().zip(SAMPLING) {
            *v = match opt_item(s, k)? {
                Some(x) => x.extract()?,
                None => return Err(value_err(format!("sampling is missing '{k}'"))),
            };
        }
        Ok(Self {
            calibration: kind,
            threshold,
            fitted: Some(CbpeModel::from_parts(
                calibrator,
                threshold,
                sampling_from(&vals),
            )),
        })
    }

    /// Short summary of the fitted reference.
    fn summary(&self) -> PyResult<String> {
        let m = self.model()?;
        let mut out = format!(
            "CBPE\n====\ncalibration: {}\nthreshold: {}\n\nsampling components\n",
            self.calibration(),
            m.threshold
        );
        for (k, v) in SAMPLING.iter().zip(sampling_values(&m.sampling)) {
            out.push_str(&format!("{:<24} {:.6}\n", format!("{k}:"), v));
        }
        Ok(out)
    }

    /// Concise representation.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the fitted state as a plain Python ``dict`` (``{"fitted": False}`` if
    /// unfitted); ``from_dict`` rebuilds the estimator from it.
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
