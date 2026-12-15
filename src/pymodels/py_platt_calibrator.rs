//! PyO3 wrapper for Platt score calibration
//! (`anofox_statistics::classification::PlattCalibrator`).

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::classification::PlattCalibrator;

use crate::pymodels::monitoring_common::{
    check_fitted_dict, item, np1, value_err, vec_bool, vec_f64,
};

/// Platt (sigmoid) calibration of classifier scores to probabilities.
///
/// Fits ``p = 1 / (1 + exp(a * score + b))`` by Newton's method on Platt's smoothed
/// targets ``(n1 + 1) / (n1 + 2)`` and ``1 / (n0 + 2)``, as scikit-learn's
/// ``_sigmoid_calibration`` (validated against scikit-learn and R ``glm``). The fitted
/// ``a``, ``b`` are the whole model: ``to_dict()`` / ``from_dict()`` persist it, and
/// ``ps.calibrate("score", model=cal)`` applies it inside Polars.
///
/// Examples
/// --------
/// >>> from polars_statistics import PlattCalibrator
/// >>> cal = PlattCalibrator().fit([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
/// >>> cal.a, cal.b
#[pyclass(name = "PlattCalibrator")]
pub struct PyPlattCalibrator {
    fitted: Option<PlattCalibrator>,
}

impl PyPlattCalibrator {
    fn model(&self) -> PyResult<&PlattCalibrator> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("PlattCalibrator"))
    }
}

#[pymethods]
impl PyPlattCalibrator {
    /// Create an unfitted Platt calibrator.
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
        slf.fitted = Some(PlattCalibrator::fit(&s, &l).map_err(value_err)?);
        Ok(slf)
    }

    /// Calibrated probabilities of ``scores``.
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

    /// Slope ``a`` of ``1 / (1 + exp(a * score + b))`` (negative for informative scores).
    #[getter]
    fn a(&self) -> PyResult<f64> {
        Ok(self.model()?.a)
    }

    /// Intercept ``b``.
    #[getter]
    fn b(&self) -> PyResult<f64> {
        Ok(self.model()?.b)
    }

    /// The calibrator kind, ``"platt"`` (read by ``ps.calibrate``).
    #[getter]
    fn kind(&self) -> String {
        "platt".to_string()
    }

    /// Build a fitted calibrator from ``a`` and ``b``.
    #[staticmethod]
    fn from_parts(a: f64, b: f64) -> PyResult<Self> {
        if !(a.is_finite() && b.is_finite()) {
            return Err(value_err("a and b must be finite"));
        }
        Ok(Self {
            fitted: Some(PlattCalibrator { a, b }),
        })
    }

    /// Rebuild a fitted calibrator from ``to_dict()`` output (keys ``a``, ``b``).
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        check_fitted_dict("PlattCalibrator", d)?;
        Self::from_parts(item(d, "a")?.extract()?, item(d, "b")?.extract()?)
    }

    /// Short summary of the fitted sigmoid.
    fn summary(&self) -> PyResult<String> {
        let m = self.model()?;
        Ok(format!(
            "PlattCalibrator\n===============\np = 1 / (1 + exp(a * score + b))\n\
             a: {}\nb: {}\n",
            m.a, m.b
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
