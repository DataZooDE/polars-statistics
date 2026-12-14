//! PyO3 wrapper for Elastic Net regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{
    ElasticNetRegressor, FittedElasticNet, FittedRegressor, Regressor,
};
use anofox_regression::{HasModelInfo, ModelInfo};

use crate::utils::{IntoNumpy, ToFaer};

/// Elastic Net regression model (L1 + L2 regularization).
///
/// Combines L1 (Lasso) and L2 (Ridge) regularization.
/// The objective function is: ||y - Xw||² + lambda * alpha * ||w||₁ + lambda * (1 - alpha) * ||w||²
///
/// Parameters
/// ----------
/// lambda_ : float, default 1.0
///     Overall regularization strength.
/// alpha : float, default 0.5
///     The ratio of L1 regularization. 0 = Ridge, 1 = Lasso.
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// max_iter : int, default 1000
///     Maximum number of iterations for coordinate descent.
/// tol : float, default 1e-4
///     Tolerance for convergence.
/// lambda_scaling : {"raw", "glmnet"}, default "raw"
///     ``"raw"`` uses ``lambda_`` as in the objective above; ``"glmnet"``
///     solves glmnet's objective ``(1/2n)||y - Xβ||² + λ[(1-α)/2 ||β||² +
///     α||β||₁]`` directly (as ``glmnet(standardize = FALSE)``;
///     anofox-regression ``LambdaScaling::Glmnet``).
/// na_action : {"omit", "exclude", "fail", "pass"}, optional
///     Handling of rows of ``X`` / ``y`` with NaN, as R ``na.action``
///     (anofox-regression ``NaAction``). ``None`` keeps the default,
///     ``"omit"``: fit the complete cases. ``"exclude"`` fits the same rows
///     but pads ``residuals`` / ``fitted_values`` (and the GLM residual
///     accessors) back to the input length with NaN (``na.exclude``);
///     ``"fail"`` raises on any NaN; ``"pass"`` hands NaN to the solver.
///     Rows cannot be dropped when ``weights`` or ``offset`` are given:
///     with NaN present that raises (clean all inputs first).
#[pyclass(name = "ElasticNet")]
pub struct PyElasticNet {
    lambda_: f64,
    alpha: f64,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    lambda_scaling: String,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedElasticNet>,
    /// Captured from the concrete fit at `fit` time — `HasModelInfo` is not a
    /// supertrait of `FittedRegressor`, so it cannot be read back from the
    /// boxed `fitted` field once type-erased.
    model_info: Option<ModelInfo>,
}

#[pymethods]
impl PyElasticNet {
    #[new]
    #[pyo3(signature = (lambda_=1.0, alpha=0.5, add_intercept=None, with_intercept=None, max_iter=1000, tol=1e-4, lambda_scaling="raw", na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lambda_: f64,
        alpha: f64,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iter: usize,
        tol: f64,
        lambda_scaling: &str,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        crate::pymodels::surface::parse_lambda_scaling(lambda_scaling)?;
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            lambda_,
            alpha,
            with_intercept,
            max_iter,
            tol,
            lambda_scaling: lambda_scaling.to_ascii_lowercase(),
            na_action: crate::pymodels::na_action::parse("ElasticNet", na_action.as_deref())?,
            fitted: None,
            model_info: None,
        })
    }

    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("ElasticNet", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let mut builder = ElasticNetRegressor::builder()
            .lambda(slf.lambda_)
            .alpha(slf.alpha)
            .with_intercept(slf.with_intercept)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol)
            .lambda_scaling(crate::pymodels::surface::parse_lambda_scaling(
                &slf.lambda_scaling,
            )?);
        if let Some(a) = slf.na_action {
            builder = builder.na_action(a);
        }
        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.model_info = Some(fitted.model_info());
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;

        let x_mat = x.to_faer();
        let predictions = fitted.predict(&x_mat);

        Ok(predictions.into_numpy(py))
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;

        Ok(fitted.intercept())
    }

    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;

        Ok(fitted.r_squared())
    }

    #[getter]
    fn lambda_value(&self) -> f64 {
        self.lambda_
    }

    #[getter]
    fn alpha_value(&self) -> f64 {
        self.alpha
    }

    /// Number of non-zero slope coefficients (anofox-regression
    /// ``FittedElasticNet::n_nonzero``).
    #[getter]
    fn n_nonzero(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        Ok(fitted.n_nonzero())
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let info = self
            .model_info
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        crate::pymodels::model_info::model_info_dict(py, info)
    }

    /// NA handling of the fit (R ``na.action``): ``"omit"`` (the default),
    /// ``"exclude"``, ``"fail"`` or ``"pass"`` (anofox-regression ``NaAction``).
    #[getter(na_action)]
    fn na_action_name(&self) -> &'static str {
        crate::pymodels::na_action::name(self.na_action)
    }

    /// Input rows dropped because ``X`` or ``y`` had a NaN (``na_action``
    /// ``"omit"`` / ``"exclude"``; 0 otherwise).
    #[getter]
    fn n_na_removed(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        Ok(crate::pymodels::na_action::n_removed(
            anofox_regression::solvers::FittedRegressor::result(fitted),
        ))
    }

    /// Response residuals ``y - fitted`` (R ``residuals(fit, type =
    /// "response")``); NaN at the dropped rows under ``na_action="exclude"``.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        Ok(anofox_regression::solvers::FittedRegressor::result(fitted)
            .residuals_expanded()
            .into_numpy(py))
    }

    /// Fitted values (the mean on the response scale); NaN at the dropped
    /// rows under ``na_action="exclude"`` (R ``fitted()`` with ``na.exclude``).
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ElasticNet"))?;
        Ok(anofox_regression::solvers::FittedRegressor::result(fitted)
            .fitted_expanded()
            .into_numpy(py))
    }

    /// Informative repr: class name plus key state; never panics if unfitted.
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
