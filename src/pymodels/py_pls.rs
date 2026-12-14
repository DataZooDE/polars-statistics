//! PyO3 wrapper for Partial Least Squares regression.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{FittedPls, FittedRegressor, PlsRegressor, Regressor};

use crate::utils::{IntoNumpy, ToFaer};

/// Partial Least Squares (PLS) regression.
///
/// Projects `X` onto a lower-dimensional space spanned by `n_components`
/// latent variables that maximize covariance with `y`, then fits a linear
/// model in that space. Useful when features are highly correlated.
///
/// Parameters
/// ----------
/// n_components : int, default 2
///     Number of PLS latent components.
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// tol : float, default 1e-6
///     Convergence tolerance for the NIPALS iterations.
/// scale : bool, default True
///     Whether to scale `X` columns to unit variance before fitting.
#[pyclass(name = "PLS")]
pub struct PyPls {
    n_components: usize,
    with_intercept: bool,
    tol: f64,
    scale: bool,
    fitted: Option<FittedPls>,
}

#[pymethods]
impl PyPls {
    #[new]
    #[pyo3(signature = (n_components=2, add_intercept=None, with_intercept=None, tol=1e-6, scale=true))]
    fn new(
        py: Python<'_>,
        n_components: usize,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        tol: f64,
        scale: bool,
    ) -> PyResult<Self> {
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            n_components,
            with_intercept,
            tol,
            scale,
            fitted: None,
        })
    }

    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("PLS", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let model = PlsRegressor::builder()
            .n_components(slf.n_components)
            .with_intercept(slf.with_intercept)
            .tolerance(slf.tol)
            .scale(slf.scale)
            .build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Project `X` onto the latent component space.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        let x_mat = x.to_faer();
        let scores = fitted.transform(&x_mat);
        Ok((&scores).into_numpy(py))
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        let coefs = &fitted.result().coefficients;
        Ok(coefs.into_numpy(py))
    }

    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.result().intercept)
    }

    #[getter]
    fn n_components(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.n_components())
    }

    /// Fraction of variance in `y` explained by each retained component.
    #[getter]
    fn explained_variance_ratio<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        let evr = fitted.explained_variance_ratio();
        Ok((&evr).into_numpy(py))
    }

    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.result().r_squared)
    }

    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.result().n_observations)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// X-weight matrix ``W`` (``p x n_components``; R ``pls::plsr(method =
    /// "oscorespls")$loading.weights``).
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.weights().into_numpy(py))
    }

    /// X-loadings ``P`` (``p x n_components``; R ``$loadings``).
    #[getter]
    fn x_loadings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.x_loadings().into_numpy(py))
    }

    /// Y-loadings ``Q`` (length ``n_components``; R ``$Yloadings``).
    #[getter]
    fn y_loadings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.y_loadings().into_numpy(py))
    }

    /// Training scores ``T`` (``n x n_components``; R ``$scores``).
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.scores().into_numpy(py))
    }

    /// Column means of X used for centring (R ``$Xmeans``).
    #[getter]
    fn x_means<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.x_means().into_numpy(py))
    }

    /// Mean of y used for centring (R ``$Ymeans``).
    #[getter]
    fn y_mean(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
        Ok(fitted.y_mean())
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PLS"))?;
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
