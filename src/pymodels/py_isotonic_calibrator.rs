//! PyO3 wrapper for the isotonic score calibrator
//! (`anofox_statistics::classification::IsotonicCalibrator`).

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::classification::IsotonicCalibrator;

use crate::pymodels::monitoring_common::{
    check_fitted_dict, item, np1, value_err, vec_bool, vec_f64,
};

/// Isotonic calibration of classifier scores to probabilities.
///
/// Fits a non-decreasing step function from scores to the share of positive labels by
/// pool-adjacent-violators, then interpolates linearly between its knots and clips to
/// the end knots, as scikit-learn's ``IsotonicRegression(out_of_bounds="clip")``
/// (validated against scikit-learn and R ``isoreg``). The fitted knots ``x``, ``y`` are
/// the whole model: ``to_dict()`` / ``from_dict()`` persist it, and
/// ``ps.calibrate("score", model=cal)`` applies it inside Polars.
///
/// Examples
/// --------
/// >>> from polars_statistics import IsotonicCalibrator
/// >>> cal = IsotonicCalibrator().fit([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
/// >>> cal.calibrate([0.2, 0.9])
#[pyclass(name = "IsotonicCalibrator")]
pub struct PyIsotonicCalibrator {
    fitted: Option<IsotonicCalibrator>,
}

impl PyIsotonicCalibrator {
    fn model(&self) -> PyResult<&IsotonicCalibrator> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("IsotonicCalibrator"))
    }
}

#[pymethods]
impl PyIsotonicCalibrator {
    /// Create an unfitted isotonic calibrator.
    #[new]
    fn new() -> Self {
        Self { fitted: None }
    }

    /// Fit the calibrator.
    ///
    /// Parameters
    /// ----------
    /// scores : array-like of shape (n_samples,)
    ///     Classifier scores (finite).
    /// labels : array-like of shape (n_samples,)
    ///     True labels (bool, or numbers where non-zero is positive).
    ///
    /// Returns
    /// -------
    /// self
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        scores: &Bound<'py, PyAny>,
        labels: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let s = vec_f64("scores", scores)?;
        let l = vec_bool("labels", labels)?;
        slf.fitted = Some(IsotonicCalibrator::fit(&s, &l).map_err(value_err)?);
        Ok(slf)
    }

    /// Calibrated probabilities of ``scores`` (NaN stays NaN).
    fn calibrate<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = vec_f64("scores", scores)?;
        Ok(np1(py, &self.model()?.calibrate(&s)))
    }

    /// Whether the calibrator has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Knot scores (increasing).
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.x))
    }

    /// Knot probabilities (non-decreasing).
    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.y))
    }

    /// Number of knots.
    #[getter]
    fn n_knots(&self) -> PyResult<usize> {
        Ok(self.model()?.x.len())
    }

    /// The calibrator kind, ``"isotonic"`` (read by ``ps.calibrate``).
    #[getter]
    fn kind(&self) -> String {
        "isotonic".to_string()
    }

    /// Build a fitted calibrator from its knots (increasing ``x``, non-decreasing ``y``).
    #[staticmethod]
    fn from_parts(x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<Self> {
        let x = vec_f64("x", x)?;
        let y = vec_f64("y", y)?;
        Ok(Self {
            fitted: Some(IsotonicCalibrator::from_parts(x, y).map_err(value_err)?),
        })
    }

    /// Rebuild a fitted calibrator from ``to_dict()`` output (keys ``x``, ``y``).
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        check_fitted_dict("IsotonicCalibrator", d)?;
        Self::from_parts(&item(d, "x")?, &item(d, "y")?)
    }

    /// Short summary of the fitted knots.
    fn summary(&self) -> PyResult<String> {
        let m = self.model()?;
        Ok(format!(
            "IsotonicCalibrator\n==================\nknots: {}\nscore range: [{}, {}]\n\
             probability range: [{}, {}]\n",
            m.x.len(),
            m.x[0],
            m.x[m.x.len() - 1],
            m.y[0],
            m.y[m.y.len() - 1]
        ))
    }

    /// Concise representation.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the fitted state as a plain Python ``dict`` (``{"fitted": False}`` if
    /// unfitted); ``from_dict`` rebuilds the calibrator from it.
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
