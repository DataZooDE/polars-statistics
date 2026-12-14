//! PyO3 wrapper for P-spline (penalized B-spline) smoother regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{FittedPSpline, FittedRegressor, PSplineRegressor, Regressor};

use crate::utils::{IntoNumpy, ToFaer};

/// Accept the predictor of this univariate smoother either as a 1-D array of
/// shape ``(n_samples,)`` or as a single-column 2-D array ``(n_samples, 1)``.
///
/// A 1-D float64 array is reshaped to one column (a zero-copy numpy view).
/// Anything that is neither a 1-D nor a 2-D float64 array raises a
/// ``TypeError`` naming the accepted shapes (previously numpy's opaque
/// "'ndarray' object is not an instance of 'ndarray'").
fn pspline_x<'py>(x: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray2<'py, f64>> {
    if let Ok(x2) = x.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok(x2);
    }
    if x.extract::<PyReadonlyArray1<'py, f64>>().is_ok() {
        let reshaped = x.call_method1("reshape", ((-1i64, 1i64),))?;
        return Ok(reshaped.extract::<PyReadonlyArray2<'py, f64>>()?);
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "PSpline expects x as a float64 numpy array of shape (n_samples,) or \
         (n_samples, 1).",
    ))
}

/// Penalized B-spline (P-spline) smoother regression.
///
/// Fits a smooth function of a single continuous predictor using a penalized
/// B-spline basis. The penalty order and smoothing parameter λ control the
/// degree of smoothing; λ is selected by GCV when not specified.
///
/// Parameters
/// ----------
/// n_basis : int, default 0
///     Number of B-spline basis functions. 0 means automatic (≈ n/4, clamped
///     to the range [6, 40]).
/// penalty_order : int, default 2
///     Order of the difference penalty (2 = cubic penalty on second
///     differences, matching the default in `mgcv`).
/// lambda_ : float or None, default None
///     Smoothing parameter. None means automatic GCV selection over a grid
///     spanning {1e-8, …, 1e8} × scale.
///
/// Notes
/// -----
/// The input matrix ``x`` must have exactly one column. Pass a design matrix
/// of shape ``(n, 1)`` — e.g. ``x.reshape(-1, 1)`` for a 1-D array.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import PSpline
/// >>> x = np.linspace(0, 1, 60).reshape(-1, 1)
/// >>> y = np.sin(2 * np.pi * x.ravel()) + 0.1 * np.random.randn(60)
/// >>> model = PSpline().fit(x, y)
/// >>> model.is_fitted()
/// True
/// >>> model.edf
/// 5.3...
/// >>> preds = model.predict(x)
/// >>> preds.shape
/// (60,)
#[pyclass(name = "PSpline")]
pub struct PyPSpline {
    n_basis: usize,
    penalty_order: usize,
    lambda: Option<f64>,
    fitted: Option<FittedPSpline>,
}

#[pymethods]
impl PyPSpline {
    #[new]
    #[pyo3(signature = (n_basis=0, penalty_order=2, lambda_=None))]
    fn new(n_basis: usize, penalty_order: usize, lambda_: Option<f64>) -> Self {
        Self {
            n_basis,
            penalty_order,
            lambda: lambda_,
            fitted: None,
        }
    }

    /// Fit the P-spline smoother to data.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples,) or (n_samples, 1)
    ///     The single predictor, as a 1-D array or a single-column matrix.
    ///     Must be float64. Multi-column input raises ``ValueError``.
    /// y : numpy.ndarray of shape (n_samples,)
    ///     Response vector.
    ///
    /// Returns
    /// -------
    /// self
    ///     The fitted model (enables method chaining).
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``x`` has more than one column.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: &Bound<'py, PyAny>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let x = pspline_x(x)?;
        crate::pymodels::errors::validate_xy("PSpline", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        // Validate single-column requirement (per RESEARCH Pitfall 2)
        if x_mat.ncols() != 1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "PSpline requires a single-column predictor matrix (n, 1).",
            ));
        }

        let mut model = PSplineRegressor::new()
            .with_n_basis(slf.n_basis)
            .with_penalty_order(slf.penalty_order);
        if let Some(lam) = slf.lambda {
            model = model.with_lambda(lam);
        }
        let model = model.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict smoothed response values for new data.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples,) or (n_samples, 1)
    ///     The single predictor, as a 1-D array or a single-column matrix.
    ///     Must be float64.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    ///     Predicted (smoothed) values.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        let x = pspline_x(x)?;
        let x_mat = x.to_faer();
        Ok(fitted.predict(&x_mat).into_numpy(py))
    }

    /// R² (coefficient of determination) of the prediction on ``(X, y)``.
    ///
    /// Defined as ``1 - SS_res / SS_tot``; ``1.0`` is a perfect fit. Consistent
    /// with :meth:`sklearn.base.RegressorMixin.score`.
    fn score<'py>(&self, x: &Bound<'py, PyAny>, y: PyReadonlyArray1<'py, f64>) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        let x = pspline_x(x)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Whether the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Effective degrees of freedom (trace of the smoother matrix).
    ///
    /// For a linear signal, ``edf ≈ 2``; for a smoothly varying function,
    /// ``edf`` reflects the complexity of the fitted curve.
    #[getter]
    fn edf(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(fitted.edf())
    }

    /// Residual variance estimate σ².
    #[getter]
    fn sigma2(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(fitted.sigma2())
    }

    /// Smoothing parameter λ of the difference penalty actually used: the
    /// GCV-selected value when ``lambda_=None`` (mgcv's ``sp`` of
    /// ``gam(y ~ s(x, bs = "ps"), method = "GCV.Cp")``), the given value
    /// otherwise.
    #[getter]
    fn lambda_(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(fitted.lambda())
    }

    /// B-spline basis coefficients (not user-interpretable directly).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(PyArray1::from_slice(py, fitted.coefficients()))
    }

    /// Coefficient of determination R².
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(fitted.result().r_squared)
    }

    /// Root mean squared error of residuals.
    #[getter]
    fn rmse(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(fitted.result().rmse)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// The ``p + 4`` knots of the cubic B-spline basis (three beyond each end
    /// of the widened data range).
    #[getter]
    fn knots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok(faer::Col::from_fn(fitted.knots().len(), |i| fitted.knots()[i]).into_numpy(py))
    }

    /// Bayesian posterior covariance of the B-spline coefficients,
    /// ``σ² (BᵀB + λ DᵀD)⁻¹`` (mgcv's ``Vp``), ``p x p``.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        Ok((&fitted.covariance()).into_numpy(py))
    }

    /// Predictions with pointwise intervals (anofox-regression
    /// ``predict_with_interval``): ``se`` is the Bayesian posterior SE of the
    /// mean (mgcv ``predict.gam(se.fit = TRUE)``) for ``"confidence"``, and
    /// adds ``sigma2`` for ``"prediction"``; the intervals use a t quantile
    /// with ``n - edf`` d.f.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples,) or (n_samples, 1)
    /// level : float, default 0.95
    /// interval : {"confidence", "prediction"}, default "confidence"
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``fit``, ``se``, ``lower``, ``upper`` (arrays).
    #[pyo3(signature = (x, level=0.95, interval="confidence"))]
    fn predict_interval<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        level: f64,
        interval: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use pyo3::types::PyDictMethods;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        if !(level > 0.0 && level < 1.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "level must be in (0, 1), got {level}"
            )));
        }
        let kind = match interval.to_ascii_lowercase().as_str() {
            "confidence" => anofox_regression::IntervalType::Confidence,
            "prediction" => anofox_regression::IntervalType::Prediction,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown interval '{other}' (expected 'confidence' or 'prediction')"
                )))
            }
        };
        let x = pspline_x(x)?;
        let r = fitted.predict_with_interval(&x.to_faer(), Some(kind), level);
        let d = pyo3::types::PyDict::new(py);
        d.set_item("fit", (&r.fit).into_numpy(py))?;
        d.set_item("se", (&r.se).into_numpy(py))?;
        d.set_item("lower", (&r.lower).into_numpy(py))?;
        d.set_item("upper", (&r.upper).into_numpy(py))?;
        Ok(d)
    }

    /// Rebuild a fitted P-spline from its parts (anofox-regression
    /// ``FittedPSpline::from_parts``): ``knots`` (``p + 4`` strictly
    /// increasing), ``coefficients`` (``p >= 4``), the positive definite
    /// ``p x p`` ``covariance``, ``sigma2 > 0``, ``0 < edf < n_observations``.
    /// The fit statistics (R², log-likelihood, ``lambda_``) of the result are
    /// NaN.
    #[staticmethod]
    fn from_parts<'py>(
        knots: Vec<f64>,
        coefficients: Vec<f64>,
        covariance: PyReadonlyArray2<'py, f64>,
        sigma2: f64,
        edf: f64,
        n_observations: usize,
    ) -> PyResult<Self> {
        let p = coefficients.len();
        let fitted = FittedPSpline::from_parts(
            knots,
            coefficients,
            &covariance.to_faer(),
            sigma2,
            edf,
            n_observations,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            n_basis: p,
            penalty_order: 2,
            lambda: None,
            fitted: Some(fitted),
        })
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PSpline"))?;
        crate::pymodels::model_info::model_info_dict(py, fitted.model_info())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }

    /// Readable multi-line summary of the results.
    fn summary(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::generic_summary(slf.as_any())
    }
}
