//! PyO3 wrapper for Ridge regression.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::inference::compute_hc_inference;
use anofox_regression::solvers::{FittedRegressor, FittedRidge, Regressor, RidgeRegressor};
use anofox_regression::HcType;

use crate::utils::{IntoNumpy, ToFaer};

/// Ridge regression model (L2 regularization).
///
/// Fits a linear model with L2 regularization to prevent overfitting.
/// The objective function is: ||y - Xw||² + lambda * ||w||²
///
/// Parameters
/// ----------
/// lambda_ : float, default 1.0
///     Regularization strength. Larger values specify stronger regularization.
/// with_intercept : bool, default True
///     Whether to include an intercept term in the model.
/// compute_inference : bool, default True
///     Whether to compute statistical inference.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// conditioning_aware : tuple of (float, float) or None, default None
///     ``(lambda_small, cond_threshold)``: choose λ from the design's
///     conditioning at fit time — ``lambda_small`` when the condition number
///     ``κ(XᵀX) <= cond_threshold``, the configured ``lambda_`` otherwise
///     (anofox-regression ``RidgeRegressorBuilder::conditioning_aware``). The
///     λ actually used is :attr:`effective_lambda`.
/// solve_method : str or None, default None
///     Solver: ``"qr"`` (default), ``"svd"`` or ``"cholesky"``
///     (anofox-regression ``RidgeRegressorBuilder::solve_method``).
/// lambda_scaling : {"raw", "glmnet"}, default "raw"
///     ``"raw"`` minimises ``||y - Xβ||² + λ||β||²``; ``"glmnet"`` uses
///     ``n·λ`` so that ``lambda_`` is on glmnet's scale
///     (``glmnet(alpha = 0, standardize = FALSE)``; anofox-regression
///     ``LambdaScaling::Glmnet``).
/// na_action : {"omit", "exclude", "fail", "pass"}, optional
///     Handling of rows of ``X`` / ``y`` with NaN, as R ``na.action``
///     (anofox-regression ``NaAction``). ``None`` keeps the default,
///     ``"omit"``: fit the complete cases. ``"exclude"`` fits the same rows
///     but pads ``residuals`` / ``fitted_values`` (and the GLM residual
///     accessors) back to the input length with NaN (``na.exclude``);
///     ``"fail"`` raises on any NaN; ``"pass"`` hands NaN to the solver.
///     Rows cannot be dropped when ``weights`` or ``offset`` are given:
///     with NaN present that raises (clean all inputs first).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import Ridge
/// >>> X = np.random.randn(60, 3)
/// >>> y = X @ [1.0, -0.5, 0.2] + 0.3 * np.random.randn(60)
/// >>> model = Ridge(lambda_=0.1).fit(X, y)
/// >>> model.is_fitted()
/// True
/// >>> model.r_squared
/// 0.9...
#[pyclass(name = "Ridge")]
pub struct PyRidge {
    lambda_: f64,
    with_intercept: bool,
    compute_inference: bool,
    confidence_level: f64,
    conditioning_aware: Option<(f64, f64)>,
    solve_method: Option<String>,
    lambda_scaling: String,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedRidge>,
}

#[pymethods]
impl PyRidge {
    #[new]
    #[pyo3(signature = (lambda_=1.0, add_intercept=None, with_intercept=None, compute_inference=true, confidence_level=0.95, conditioning_aware=None, solve_method=None, lambda_scaling="raw", na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lambda_: f64,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
        confidence_level: f64,
        conditioning_aware: Option<(f64, f64)>,
        solve_method: Option<String>,
        lambda_scaling: &str,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        crate::pymodels::surface::parse_solve_method(solve_method.as_deref())?;
        crate::pymodels::surface::parse_lambda_scaling(lambda_scaling)?;
        if let Some((lambda_small, cond_threshold)) = conditioning_aware {
            if !(lambda_small.is_finite() && lambda_small >= 0.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "conditioning_aware lambda_small must be finite and >= 0, got {lambda_small}"
                )));
            }
            if cond_threshold.is_nan() || cond_threshold <= 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "conditioning_aware cond_threshold must be > 0, got {cond_threshold}"
                )));
            }
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            lambda_,
            with_intercept,
            compute_inference,
            confidence_level,
            conditioning_aware,
            solve_method,
            lambda_scaling: lambda_scaling.to_ascii_lowercase(),
            na_action: crate::pymodels::na_action::parse("Ridge", na_action.as_deref())?,
            fitted: None,
        })
    }

    /// Fit the Ridge regression model.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    /// y : numpy.ndarray of shape (n_samples,)
    ///     Response vector.
    ///
    /// Returns
    /// -------
    /// self
    ///     The fitted model (enables method chaining).
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("Ridge", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let model = slf.regressor()?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Whether the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Fitted slope coefficients (excludes intercept).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Fitted intercept, or None when with_intercept=False.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.intercept())
    }

    /// Coefficient of determination R².
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.r_squared())
    }

    /// Adjusted R² accounting for number of predictors.
    #[getter]
    fn adj_r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.result().adj_r_squared)
    }

    /// The regularization strength lambda_ used at construction time.
    #[getter]
    fn lambda_value(&self) -> f64 {
        self.lambda_
    }

    /// The λ the fit actually used: ``lambda_``, or ``lambda_small`` when
    /// ``conditioning_aware`` picked it for a well-conditioned design.
    #[getter]
    fn effective_lambda(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        Ok(fitted.lambda())
    }

    /// Coefficient covariance ``σ² · M`` with ``M`` the variance factor (the
    /// ridge sandwich for ``lambda_ > 0``, R ``vcov(lm)`` at ``lambda_ = 0``),
    /// intercept first when fitted; aliased rows / columns are zero
    /// (anofox-regression ``FittedRidge::vcov``). ``None`` without a variance
    /// factor (fits from moments).
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        Ok(fitted.vcov().as_ref().map(|m| m.into_numpy(py)))
    }

    /// The λ a fit of this configuration would use on ``x``: ``lambda_``, or
    /// ``lambda_small`` when ``conditioning_aware`` is set and
    /// ``κ(XᵀX) <= cond_threshold`` (anofox-regression
    /// ``RidgeRegressor::select_lambda``). Does not need a fitted model.
    fn select_lambda<'py>(&self, x: PyReadonlyArray2<'py, f64>) -> PyResult<f64> {
        Ok(self.regressor()?.select_lambda(&x.to_faer()))
    }

    /// Condition number ``κ(XᵀX) = (σ_max / σ_min)²`` of the design a ridge
    /// fit penalises (columns centred when ``with_intercept``); ``inf`` for a
    /// rank-deficient design (anofox-regression ``gram_condition_number``).
    fn gram_condition_number<'py>(&self, x: PyReadonlyArray2<'py, f64>) -> f64 {
        anofox_regression::solvers::gram_condition_number(&x.to_faer(), self.with_intercept)
    }

    /// Exact leave-one-out quantities of the ridge fit (same λ): the ridge
    /// hat-matrix diagonal, the LOO residuals ``(yᵢ − ŷᵢ) / (1 − hᵢ)``, the
    /// LOO predictions and the PRESS statistics.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The training feature matrix.
    /// y : array-like of shape (n_samples,)
    ///     The training target.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``leverage``, ``loo_residual``, ``loo_fitted`` (arrays) and
    ///     ``press``, ``press_rmse``, ``loo_r_squared``, ``n``.
    ///
    /// Examples
    /// --------
    /// >>> loo = Ridge(lambda_=0.5).fit(X, y).loo(X, y)
    /// >>> loo["press"], loo["loo_r_squared"]
    fn loo<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        let r = fitted
            .loo(&x.to_faer(), &y.to_faer())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("leverage", (&r.leverage).into_numpy(py))?;
        dict.set_item("loo_residual", (&r.loo_residual).into_numpy(py))?;
        dict.set_item("loo_fitted", (&r.loo_fitted).into_numpy(py))?;
        dict.set_item("press", r.press.press)?;
        dict.set_item("press_rmse", r.press.press_rmse)?;
        dict.set_item("loo_r_squared", r.press.loo_r_squared)?;
        dict.set_item("n", r.press.n)?;
        Ok(dict)
    }

    /// Compute HC (heteroskedasticity-consistent) standard errors.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model (without intercept column).
    /// hc_type : str, default "hc1"
    ///     HC variant: "hc0", "hc1", "hc2", or "hc3".
    ///
    /// Returns
    /// -------
    /// dict
    ///     Dictionary with keys: std_errors, t_statistics, p_values,
    ///     conf_interval_lower, conf_interval_upper, and optionally
    ///     intercept_std_error, intercept_t_statistic, intercept_p_value.
    #[pyo3(signature = (x, hc_type="hc1"))]
    fn hc_inference<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        hc_type: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        let hc = match hc_type {
            "hc0" => HcType::HC0,
            "hc2" => HcType::HC2,
            "hc3" => HcType::HC3,
            _ => HcType::HC1,
        };
        let x_mat = x.to_faer();
        let result_data = fitted.result();
        let residuals = result_data.residuals.clone();
        let coef = result_data.coefficients.clone();
        let intercept = fitted.intercept();
        let aliased = vec![false; x_mat.ncols()];
        let result = compute_hc_inference(
            &x_mat,
            &coef,
            intercept,
            &residuals,
            &aliased,
            true,
            hc,
            self.confidence_level,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("std_errors", result.std_errors.into_numpy(py))?;
        dict.set_item("t_statistics", result.t_statistics.into_numpy(py))?;
        dict.set_item("p_values", result.p_values.into_numpy(py))?;
        dict.set_item(
            "conf_interval_lower",
            result.conf_interval_lower.into_numpy(py),
        )?;
        dict.set_item(
            "conf_interval_upper",
            result.conf_interval_upper.into_numpy(py),
        )?;
        if let Some(ref int_inf) = result.intercept {
            dict.set_item("intercept_std_error", int_inf.std_error)?;
            dict.set_item("intercept_t_statistic", int_inf.t_statistic)?;
            dict.set_item("intercept_p_value", int_inf.p_value)?;
        }
        Ok(dict)
    }

    /// Fit Ridge from a :class:`MomentAccumulator` without materialising the
    /// full design matrix.
    ///
    /// Mathematically equivalent to ``fit`` when the centered Gram matrix is
    /// well-conditioned.  Per-row statistics (R², residuals, AIC, BIC) are
    /// ``NaN`` in the result because individual rows are not retained.
    ///
    /// Parameters
    /// ----------
    /// acc : MomentAccumulator
    ///     Populated accumulator.
    ///
    /// Returns
    /// -------
    /// self
    fn fit_from_accumulator<'py>(
        mut slf: PyRefMut<'py, Self>,
        acc: &crate::pymodels::py_moment_accumulator::PyMomentAccumulator,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let model = RidgeRegressor::builder()
            .lambda(slf.lambda_)
            .with_intercept(slf.with_intercept)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .build();
        let fitted: FittedRidge = model
            .fit_from_accumulator(&acc.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        slf.fitted = Some(fitted);
        Ok(slf)
    }
    /// Standard errors of coefficients (``None`` unless ``compute_inference=True``).
    ///
    /// For ``lambda_ > 0`` these are the ridge sandwich SEs and
    /// ``t_statistics``/``p_values`` are ``None`` (a t-test on shrunken
    /// coefficients is not valid; anofox-regression >= 0.5.14); ``lambda_ ==
    /// 0`` delegates to OLS.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted
            .result()
            .std_errors
            .as_ref()
            .map(|se| se.into_numpy(py)))
    }

    /// t-statistics for coefficients (``None`` unless ``compute_inference=True``
    /// and ``lambda_ == 0``; a t-test on shrunken ridge coefficients is not valid).
    #[getter]
    fn t_statistics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|ts| ts.into_numpy(py)))
    }

    /// P-values for coefficient significance tests (``None`` unless
    /// ``compute_inference=True`` and ``lambda_ == 0``).
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    /// Standard error of the intercept (``None`` unless ``compute_inference=True``).
    #[getter]
    fn intercept_std_error(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.result().intercept_std_error)
    }

    /// Variance factor ``M`` with ``Var(x0' beta) = sigma^2 x0' M x0``.
    ///
    /// For ``lambda_ > 0`` this is the ridge sandwich ``A X'X A``, ``A =
    /// (X'X + lambda P)^-1``; for ``lambda_ == 0`` it is ``(X'X)^-1``.
    /// ``(p+1) x (p+1)`` with an intercept (index 0), ``p x p`` without;
    /// aliased rows/columns are zero. ``None`` for fits from moments.
    fn variance_factor<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        Ok(fitted.variance_factor().map(|m| m.into_numpy(py)))
    }

    /// Leverage ``x0' M x0`` of new rows (one column per feature; aliased
    /// columns are ignored). ``NaN`` when no variance factor is available.
    fn leverage_new<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;

        let x_new_mat = x_new.to_faer();
        let expected = fitted.coefficients().nrows();
        if x_new_mat.ncols() != expected {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Ridge.leverage_new: x_new has {} columns but the model was fit with {} \
                 feature(s) — they must match.",
                x_new_mat.ncols(),
                expected
            )));
        }
        Ok(fitted.leverage_new(&x_new_mat).into_numpy(py))
    }

    /// Predictions with standard errors and intervals (R
    /// ``predict.lm(se.fit = TRUE, interval = ...)``).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     New data (same feature columns as the fit, no intercept column).
    /// level : float, default 0.95
    ///     Interval level in (0, 1).
    /// interval : str, default "confidence"
    ///     ``"confidence"`` (mean response) or ``"prediction"`` (new
    ///     observation, ``fit ± t·sqrt(se_fit² + σ²)``).
    /// scale : str, default "response"
    ///     ``"response"`` or ``"link"`` (identical for a linear model).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``fit``, ``se_fit``, ``lower``, ``upper`` (arrays), ``df`` (t degrees
    ///     of freedom; ``inf`` for GLMs, which use the normal quantile),
    ///     ``residual_scale`` (σ for linear models, ``None`` for GLMs),
    ///     ``level``, ``interval``, ``scale``.
    ///
    /// Examples
    /// --------
    /// >>> out = model.predict_se(X_new, level=0.9)
    /// >>> out["fit"], out["se_fit"], out["lower"], out["upper"]
    #[pyo3(signature = (x, level=0.95, interval="confidence", scale="response"))]
    fn predict_se<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        level: f64,
        interval: &str,
        scale: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        crate::pymodels::surface::predict_se_dict(py, fitted, x, level, interval, scale)
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
        crate::pymodels::model_info::model_info_dict(py, fitted.model_info())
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ridge"))?;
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

impl PyRidge {
    /// The configured (unfitted) regressor.
    fn regressor(&self) -> PyResult<RidgeRegressor> {
        let mut builder = RidgeRegressor::builder()
            .lambda(self.lambda_)
            .with_intercept(self.with_intercept)
            .compute_inference(self.compute_inference)
            .confidence_level(self.confidence_level)
            .lambda_scaling(crate::pymodels::surface::parse_lambda_scaling(
                &self.lambda_scaling,
            )?);
        if let Some(solver) =
            crate::pymodels::surface::parse_solve_method(self.solve_method.as_deref())?
        {
            builder = builder.solve_method(solver);
        }
        if let Some((lambda_small, cond_threshold)) = self.conditioning_aware {
            builder = builder.conditioning_aware(lambda_small, cond_threshold);
        }
        if let Some(a) = self.na_action {
            builder = builder.na_action(a);
        }
        Ok(builder.build())
    }
}
