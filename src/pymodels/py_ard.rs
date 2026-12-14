//! PyO3 wrapper for ARD (Automatic Relevance Determination) regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{ArdRegressor, FittedArd, FittedRegressor, Regressor};

use crate::utils::{IntoNumpy, ToFaer};

/// Automatic Relevance Determination (ARD) regression.
///
/// Extends Bayesian Ridge with per-feature precision hyperparameters `lambda_j`.
/// Features whose precision exceeds `threshold_lambda` are pruned (coefficient
/// set to zero). The `lambdas` getter returns all per-feature precisions
/// including pruned ones.
///
/// Parameters
/// ----------
/// fit_intercept : bool, default True
///     Whether to fit an intercept. The design matrix is centered when True.
/// max_iter : int, default 300
///     Maximum EM iterations.
/// tol : float, default 1e-3
///     Convergence tolerance on the max coefficient change.
/// alpha_1 : float, default 1e-6
///     Shape parameter of the Gamma prior over noise precision.
/// alpha_2 : float, default 1e-6
///     Rate parameter of the Gamma prior over noise precision.
/// lambda_1 : float, default 1e-6
///     Shape parameter of the Gamma prior over per-feature weight precision.
/// lambda_2 : float, default 1e-6
///     Rate parameter of the Gamma prior over per-feature weight precision.
/// threshold_lambda : float, default 10000.0
///     Features with precision above this threshold are pruned.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import ARD
/// >>> X = np.random.randn(80, 4)
/// >>> y = X[:, 0] - 0.5 * X[:, 1] + 0.1 * np.random.randn(80)
/// >>> model = ARD().fit(X, y)
/// >>> model.is_fitted()
/// True
/// >>> model.coefficients  # irrelevant features pruned toward zero
/// array([...])
#[pyclass(name = "ARD")]
pub struct PyARD {
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    alpha_1: f64,
    alpha_2: f64,
    lambda_1: f64,
    lambda_2: f64,
    threshold_lambda: f64,
    fitted: Option<FittedArd>,
}

#[pymethods]
impl PyARD {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (fit_intercept=true, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, threshold_lambda=10000.0))]
    fn new(
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        alpha_1: f64,
        alpha_2: f64,
        lambda_1: f64,
        lambda_2: f64,
        threshold_lambda: f64,
    ) -> Self {
        Self {
            fit_intercept,
            max_iter,
            tol,
            alpha_1,
            alpha_2,
            lambda_1,
            lambda_2,
            threshold_lambda,
            fitted: None,
        }
    }

    /// Fit the ARD regression model.
    ///
    /// Raises `ValueError` on singular design matrix or dimension mismatch.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("ARD", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let model = ArdRegressor::builder()
            .with_intercept(slf.fit_intercept)
            .max_iter(slf.max_iter)
            .tolerance(slf.tol)
            .alpha_1(slf.alpha_1)
            .alpha_2(slf.alpha_2)
            .lambda_1(slf.lambda_1)
            .lambda_2(slf.lambda_2)
            .threshold_lambda(slf.threshold_lambda)
            .build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict response values for new data.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    ///     Predicted values.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        let x_mat = x.to_faer();
        Ok(fitted.predict(&x_mat).into_numpy(py))
    }

    /// R² (coefficient of determination) of the prediction on ``(X, y)``.
    ///
    /// Defined as ``1 - SS_res / SS_tot``; ``1.0`` is a perfect fit. Consistent
    /// with :meth:`sklearn.base.RegressorMixin.score`.
    fn score<'py>(
        &self,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Whether the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Fitted slope coefficients (pruned features have near-zero coefficients).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Fitted intercept, or None when fit_intercept=False.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(fitted.intercept())
    }

    /// Coefficient of determination R².
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(fitted.result().r_squared)
    }

    /// Residuals (y − ŷ) for the training data.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok((&fitted.result().residuals).into_numpy(py))
    }

    /// Estimated noise precision hyperparameter (alpha).
    #[getter]
    fn alpha_(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(fitted.alpha())
    }

    /// Per-feature precision hyperparameters (lambda_j).
    ///
    /// Length equals the number of input features. Features with
    /// `lambda_j > threshold_lambda` have been pruned (coefficient set to 0).
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(PyArray1::from_iter(py, fitted.lambdas().iter().copied()))
    }

    /// Number of observations used in the fit.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;

        Ok(fitted.result().n_observations)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Posterior predictive standard deviation of new rows,
    /// ``sqrt((x − x̄)ᵀ Σ (x − x̄) + 1/α)``, as scikit-learn's
    /// ``predict(X, return_std=True)`` (≥ 1.9).
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     New data.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    ///     Predictive standard deviations.
    ///
    /// Examples
    /// --------
    /// >>> m = ARD().fit(X, y)
    /// >>> mean, sd = m.predict(X_new), m.predict_std(X_new)
    fn predict_std<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        let x_mat = x.to_faer();
        let expected = fitted.coefficients().nrows();
        if x_mat.ncols() != expected {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ARD.predict_std: x has {} columns but the model was fit with {}",
                x_mat.ncols(),
                expected
            )));
        }
        Ok(fitted.predict_std(&x_mat).into_numpy(py))
    }

    /// Posterior standard deviations and central credible intervals of the
    /// coefficients and the intercept (Gaussian posterior).
    ///
    /// Parameters
    /// ----------
    /// level : float, default 0.95
    ///     Credible level in (0, 1).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``level``, ``sd``, ``lower``, ``upper`` (per coefficient),
    ///     ``intercept_sd`` and ``intercept_interval`` (``(lower, upper)``;
    ///     ``None`` without an intercept).
    ///
    /// Examples
    /// --------
    /// >>> ci = ARD().fit(X, y).credible_intervals(0.9)
    /// >>> ci["lower"], ci["upper"]
    #[pyo3(signature = (level=0.95))]
    fn credible_intervals<'py>(
        &self,
        py: Python<'py>,
        level: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        if !(level > 0.0 && level < 1.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "level must be in (0, 1), got {level}"
            )));
        }
        let ci = fitted.credible_intervals(level);
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("level", ci.level)?;
        dict.set_item("sd", PyArray1::from_slice(py, &ci.sd))?;
        dict.set_item("lower", PyArray1::from_slice(py, &ci.lower))?;
        dict.set_item("upper", PyArray1::from_slice(py, &ci.upper))?;
        dict.set_item("intercept_sd", ci.intercept_sd)?;
        dict.set_item("intercept_interval", ci.intercept_interval)?;
        Ok(dict)
    }

    /// 0-based indices of the features kept (``λ_j < threshold_lambda``).
    #[getter]
    fn kept_features(&self) -> PyResult<Vec<usize>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        Ok(fitted.kept_features().to_vec())
    }

    /// Posterior covariance over the kept features, ``k x k`` (sklearn ``sigma_``).
    #[getter]
    fn sigma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        Ok(fitted.sigma().into_numpy(py))
    }

    /// Posterior variance of every coefficient (length ``p``; 0 for pruned
    /// features).
    #[getter]
    fn sigma_diag<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        Ok(fitted.sigma_diag().into_numpy(py))
    }

    /// Whether the evidence maximisation met its stopping rule (anofox-regression
    /// ``IterativeFit::converged``).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        Ok(anofox_regression::solvers::IterativeFit::converged(fitted))
    }

    /// Iterations the evidence maximisation used (anofox-regression ``IterativeFit::iterations``).
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
        Ok(anofox_regression::solvers::IterativeFit::iterations(fitted))
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ARD"))?;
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
