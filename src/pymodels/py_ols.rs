//! PyO3 wrapper for OLS regression.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use anofox_regression::prelude::*;
use anofox_regression::solvers::{FittedOls, OlsRegressor, Regressor};
use anofox_regression::{HcType, SolverType};

use crate::utils::{IntoNumpy, ToFaer};

/// Ordinary Least Squares regression model.
///
/// Fits a linear model with coefficients w = (w1, ..., wp) to minimize
/// the residual sum of squares between the observed targets and the
/// predictions.
///
/// Parameters
/// ----------
/// with_intercept : bool, default True
///     Whether to include an intercept term in the model.
/// compute_inference : bool, default True
///     Whether to compute statistical inference (std errors, t-stats, p-values).
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// alias_tolerance : float, default 1e-7
///     Relative tolerance of R `lm`'s rank-deficiency (aliasing) test: a
///     column whose residual norm, after projecting out the intercept and
///     the earlier kept columns, is below `alias_tolerance` times its own
///     norm is aliased (NaN coefficient). Default matches R `lm` /
///     anofox-regression's `LM_ALIAS_TOLERANCE`.
/// rank_tolerance : float, default 1e-10
///     Numerical rank threshold of the SVD / Cholesky solvers (relative to
///     the largest singular value / pivot) and of the constant-column check
///     (anofox-regression ``OlsRegressorBuilder::rank_tolerance``). The
///     R-``lm`` aliasing test of the default QR solver is set by
///     ``alias_tolerance``.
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
/// >>> from polars_statistics import OLS
/// >>>
/// >>> X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
/// >>> y = np.array([6, 8, 9, 11])
/// >>>
/// >>> model = OLS()
/// >>> model.fit(X, y)
/// >>> model.coefficients
/// array([1., 2.])
/// >>> model.intercept
/// 3.0
#[pyclass(name = "OLS")]
pub struct PyOLS {
    with_intercept: bool,
    compute_inference: bool,
    confidence_level: f64,
    solve_method: Option<String>,
    alias_tolerance: f64,
    rank_tolerance: f64,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedOls>,
}

#[pymethods]
impl PyOLS {
    /// Create a new OLS model.
    #[new]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true, confidence_level=0.95, solve_method=None, alias_tolerance=1e-7, rank_tolerance=1e-10, na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
        confidence_level: f64,
        solve_method: Option<String>,
        alias_tolerance: f64,
        rank_tolerance: f64,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        if !(alias_tolerance.is_finite() && alias_tolerance >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "alias_tolerance must be finite and >= 0, got {alias_tolerance}"
            )));
        }
        if !(rank_tolerance.is_finite() && rank_tolerance >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "rank_tolerance must be finite and >= 0, got {rank_tolerance}"
            )));
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            with_intercept,
            compute_inference,
            confidence_level,
            solve_method,
            alias_tolerance,
            rank_tolerance,
            na_action: crate::pymodels::na_action::parse("OLS", na_action.as_deref())?,
            fitted: None,
        })
    }

    /// Fit the model to the data.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Training data.
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted model.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("OLS", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let mut builder = OlsRegressor::builder()
            .with_intercept(slf.with_intercept)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .alias_tolerance(slf.alias_tolerance)
            .rank_tolerance(slf.rank_tolerance);
        if let Some(ref solver_str) = slf.solve_method {
            let solver = match solver_str.as_str() {
                "svd" => SolverType::Svd,
                "cholesky" => SolverType::Cholesky,
                _ => SolverType::Qr,
            };
            builder = builder.solve_method(solver);
        }
        if let Some(a) = slf.na_action {
            builder = builder.na_action(a);
        }
        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict using the linear model.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Samples to predict.
    ///
    /// Returns
    /// -------
    /// array of shape (n_samples,)
    ///     Predicted values.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Check if the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get the model coefficients (excluding intercept).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Get the intercept term.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.intercept())
    }

    /// Get R-squared value.
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.r_squared())
    }

    /// Get adjusted R-squared value.
    #[getter]
    fn adj_r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().adj_r_squared)
    }

    /// Get root mean squared error.
    #[getter]
    fn rmse(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().rmse)
    }

    /// Get mean squared error.
    #[getter]
    fn mse(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().mse)
    }

    /// Get F-statistic for overall model significance.
    #[getter]
    fn f_statistic(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().f_statistic)
    }

    /// Get p-value for F-statistic.
    #[getter]
    fn f_pvalue(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().f_pvalue)
    }

    /// Get Akaike Information Criterion.
    #[getter]
    fn aic(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().aic)
    }

    /// Get Bayesian Information Criterion.
    #[getter]
    fn bic(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().bic)
    }

    /// Get log-likelihood.
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().log_likelihood)
    }

    /// Get standard errors of coefficients.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted
            .result()
            .std_errors
            .as_ref()
            .map(|se| se.into_numpy(py)))
    }

    /// Get t-statistics for coefficients.
    #[getter]
    fn t_statistics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|ts| ts.into_numpy(py)))
    }

    /// Get p-values for coefficient significance tests.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    /// Get lower bounds of coefficient confidence intervals.
    #[getter]
    fn conf_interval_lower<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted
            .result()
            .conf_interval_lower
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Get upper bounds of coefficient confidence intervals.
    #[getter]
    fn conf_interval_upper<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted
            .result()
            .conf_interval_upper
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Get the standard error of the intercept.
    #[getter]
    fn intercept_std_error(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().intercept_std_error)
    }

    /// Get the t-statistic of the intercept.
    #[getter]
    fn intercept_t_statistic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().intercept_t_statistic)
    }

    /// Get the p-value of the intercept.
    #[getter]
    fn intercept_p_value(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().intercept_p_value)
    }

    /// Get the confidence interval of the intercept, as ``(lower, upper)``.
    #[getter]
    fn intercept_conf_interval(&self) -> PyResult<Option<(f64, f64)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().intercept_conf_interval)
    }

    /// Get residuals.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().residuals_expanded().into_numpy(py))
    }

    /// Get fitted values.
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().fitted_expanded().into_numpy(py))
    }

    /// Get number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().n_observations)
    }

    /// Get number of parameters (including intercept).
    #[getter]
    fn n_parameters(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.result().n_parameters)
    }

    /// Compute HC (heteroskedasticity-consistent) standard errors.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        let hc = match hc_type {
            "hc0" => HcType::HC0,
            "hc2" => HcType::HC2,
            "hc3" => HcType::HC3,
            _ => HcType::HC1,
        };

        let x_mat = x.to_faer();
        let result = fitted
            .hc_inference(&x_mat, hc)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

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

    /// Get a formatted summary of the regression results.
    fn summary(&self) -> PyResult<String> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        let result = fitted.result();
        let mut summary = String::new();

        summary.push_str("OLS Regression Results\n");
        summary.push_str("=======================\n\n");

        summary.push_str(&format!(
            "Observations:     {:>10}\n",
            result.n_observations
        ));
        summary.push_str(&format!("Df Residuals:     {:>10}\n", result.residual_df()));
        summary.push_str(&format!("Df Model:         {:>10}\n", result.model_df()));
        summary.push('\n');

        summary.push_str(&format!("R-squared:        {:>10.6}\n", result.r_squared));
        summary.push_str(&format!(
            "Adj. R-squared:   {:>10.6}\n",
            result.adj_r_squared
        ));
        summary.push_str(&format!("F-statistic:      {:>10.4}\n", result.f_statistic));
        summary.push_str(&format!("Prob (F):         {:>10.4e}\n", result.f_pvalue));
        summary.push('\n');

        summary.push_str(&format!("AIC:              {:>10.2}\n", result.aic));
        summary.push_str(&format!("BIC:              {:>10.2}\n", result.bic));
        summary.push_str(&format!(
            "Log-Likelihood:   {:>10.2}\n",
            result.log_likelihood
        ));
        summary.push('\n');

        if let Some(ref se) = result.std_errors {
            summary.push_str("Coefficients:\n");
            summary.push_str("-------------------------------------------------\n");
            summary.push_str("            coef    std err          t    P>|t|\n");
            summary.push_str("-------------------------------------------------\n");

            // Intercept
            if let Some(intercept) = result.intercept {
                let int_se = result.intercept_std_error.unwrap_or(f64::NAN);
                let int_t = result.intercept_t_statistic.unwrap_or(f64::NAN);
                let int_p = result.intercept_p_value.unwrap_or(f64::NAN);
                summary.push_str(&format!(
                    "const   {:>8.4}  {:>8.4}  {:>9.3}  {:>8.4}\n",
                    intercept, int_se, int_t, int_p
                ));
            }

            // Coefficients
            for i in 0..result.coefficients.nrows() {
                let coef = result.coefficients[i];
                let coef_se = se[i];
                let coef_t = result.t_statistics.as_ref().map_or(f64::NAN, |t| t[i]);
                let coef_p = result.p_values.as_ref().map_or(f64::NAN, |p| p[i]);

                summary.push_str(&format!(
                    "x{}      {:>8.4}  {:>8.4}  {:>9.3}  {:>8.4}\n",
                    i + 1,
                    coef,
                    coef_se,
                    coef_t,
                    coef_p
                ));
            }
            summary.push_str("-------------------------------------------------\n");
        }

        Ok(summary)
    }

    /// Fit OLS from a :class:`MomentAccumulator` without materialising the
    /// full design matrix.
    ///
    /// Mathematically equivalent to ``fit`` when the centered Gram matrix is
    /// well-conditioned.  Per-row statistics (R², residuals, AIC, BIC) are
    /// ``NaN`` in the result because the individual rows are not retained.
    ///
    /// Parameters
    /// ----------
    /// acc : MomentAccumulator
    ///     Populated accumulator.  Must have been built with the same number
    ///     of features as the model is intended to receive.
    ///
    /// Returns
    /// -------
    /// self
    fn fit_from_accumulator<'py>(
        mut slf: PyRefMut<'py, Self>,
        acc: &crate::pymodels::py_moment_accumulator::PyMomentAccumulator,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mut builder = OlsRegressor::builder()
            .with_intercept(slf.with_intercept)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .alias_tolerance(slf.alias_tolerance);
        if let Some(ref solver_str) = slf.solve_method.clone() {
            let solver = match solver_str.as_str() {
                "svd" => SolverType::Svd,
                "cholesky" => SolverType::Cholesky,
                _ => SolverType::Qr,
            };
            builder = builder.solve_method(solver);
        }
        let model = builder.build();
        let fitted = model
            .fit_from_accumulator(&acc.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Variance factor ``M`` with ``Var(x0' beta) = sigma^2 x0' M x0``
    /// (``(X'X)^-1``). ``(p+1) x (p+1)`` with an intercept (index 0), ``p x
    /// p`` without; aliased rows/columns are zero. ``None`` for fits from
    /// moments (e.g. :meth:`fit_from_accumulator`).
    fn variance_factor<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        Ok(fitted.variance_factor().as_ref().map(|m| m.into_numpy(py)))
    }

    /// Leverage ``x0' M x0`` of new rows (one column per feature; aliased
    /// columns are ignored). ``NaN`` when no variance factor is available
    /// (e.g. a fit from moments).
    fn leverage_new<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;

        let x_new_mat = x_new.to_faer();
        let expected = fitted.coefficients().nrows();
        if x_new_mat.ncols() != expected {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "OLS.leverage_new: x_new has {} columns but the model was fit with {} \
                 feature(s) — they must match.",
                x_new_mat.ncols(),
                expected
            )));
        }
        Ok(fitted.leverage_new(&x_new_mat).into_numpy(py))
    }

    /// Per-observation diagnostics of the fit (R ``broom::augment``): pass the
    /// training data (without the intercept column).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model.
    /// y : array-like of shape (n_samples,)
    ///     The target values used to fit the model.
    /// residual_type : str, optional
    ///     ``"response"`` (default), ``"pearson"``, or ``"deviance"``.
    ///
    /// Returns
    /// -------
    /// dict
    ///     Keys: fitted, residual, resid_type, std_residual, stud_residual,
    ///     leverage, cooks_d, dffits, loo_residual, loo_fitted,
    ///     approx_loo_fitted, approx_loo_residual.
    #[pyo3(signature = (x, y, residual_type=None))]
    fn augment<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        residual_type: Option<String>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        crate::pymodels::augment::augment_dict(py, fitted, x, y, None, residual_type.as_deref())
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        crate::pymodels::surface::predict_se_dict(py, fitted, x, level, interval, scale)
    }

    /// Coefficient covariance matrix ``σ² (X'X)⁻¹`` (R ``vcov``), intercept
    /// first when fitted. ``None`` for fits without a variance factor.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray or None
    ///     ``(p+1, p+1)`` with an intercept, ``(p, p)`` without.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        Ok(fitted.vcov().as_ref().map(|m| m.into_numpy(py)))
    }

    /// Heteroskedasticity-consistent (sandwich) covariance matrix, as R
    /// ``sandwich::vcovHC(fit, type = ...)``.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model (no intercept column).
    /// hc_type : str, default "hc1"
    ///     ``"hc0"``, ``"hc1"``, ``"hc2"`` or ``"hc3"``.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(p+1, p+1)`` covariance (intercept first when fitted).
    ///
    /// Examples
    /// --------
    /// >>> V = model.hc_vcov(X, hc_type="hc3")
    /// >>> np.sqrt(np.diag(V))  # robust standard errors
    #[pyo3(signature = (x, hc_type="hc1"))]
    fn hc_vcov<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        hc_type: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        let hc = crate::pymodels::surface::parse_hc(hc_type)?;
        let x_mat = x.to_faer();
        let v = fitted
            .hc_vcov(&x_mat, hc)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((&v).into_numpy(py))
    }

    /// Cluster-robust (sandwich) covariance matrix, as R
    /// ``sandwich::vcovCL(fit, cluster = ..., type = ..., cadjust = ...)``.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model (no intercept column).
    /// clusters : array-like of int
    ///     Cluster labels: 1-D for one clustering dimension, or 2-D
    ///     ``(n_samples, d)`` for multi-way clustering (Cameron–Gelbach–Miller
    ///     inclusion–exclusion). Any integer labels; they are re-coded.
    /// cluster_type : str, default "hc1"
    ///     Meat variant (``vcovCL`` ``type``): ``"hc0"``, ``"hc1"`` (Stata
    ///     CR1 with ``cadjust``), ``"hc2"`` (Bell–McCaffrey CR2) or ``"hc3"``.
    /// cadjust : bool, default True
    ///     Multiply each dimension's meat by ``G/(G − 1)``.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(p+1, p+1)`` covariance (intercept first when fitted).
    ///
    /// Examples
    /// --------
    /// >>> V = model.cluster_vcov(X, firm_id)                    # one-way
    /// >>> V2 = model.cluster_vcov(X, np.c_[firm_id, year_id])   # two-way
    #[pyo3(signature = (x, clusters, cluster_type="hc1", cadjust=true))]
    fn cluster_vcov<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        clusters: &Bound<'py, PyAny>,
        cluster_type: &str,
        cadjust: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        let codes = crate::pymodels::surface::cluster_codes(clusters)?;
        let x_mat = x.to_faer();
        crate::pymodels::surface::check_cluster_rows(&codes, x_mat.nrows())?;
        let options = crate::pymodels::surface::cluster_options(cluster_type, cadjust)?;
        let refs: Vec<&[usize]> = codes.iter().map(|c| c.as_slice()).collect();
        let v = fitted
            .cluster_vcov(&x_mat, &refs, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((&v).into_numpy(py))
    }

    /// Component-plus-residual (partial residual) data, as R
    /// ``residuals(fit, type = "partial")`` / ``car::crPlots``: for each
    /// non-aliased feature ``j`` the component ``b_j (x_j − mean(x_j))``
    /// (uncentred without an intercept) and ``residual + component``.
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
    ///     ``terms`` (0-based feature columns), ``component`` and
    ///     ``partial_residual`` (``(n_samples, n_terms)`` arrays).
    ///
    /// Examples
    /// --------
    /// >>> pr = model.partial_residuals(X, y)
    /// >>> pr["partial_residual"][:, 0]  # plot against X[:, 0]
    fn partial_residuals<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        crate::pymodels::surface::partial_residuals_dict(py, fitted, x, y)
    }

    /// Added-variable (partial regression) plot coordinates, as
    /// ``car::avPlots`` on ``lm(y ~ x)``: ``x_j`` and ``y`` each
    /// regressed on the other columns (and the intercept); the slope
    /// through the origin equals the coefficient ``b_j``.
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
    ///     ``terms``, ``x_residual`` and ``y_residual`` (``(n_samples,
    ///     n_features)`` arrays) and ``slope`` (one per feature).
    ///
    /// Examples
    /// --------
    /// >>> av = model.added_variable(X, y)
    /// >>> av["slope"]  # == model.coefficients
    fn added_variable<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        crate::pymodels::surface::added_variable_dict(py, x, y, None, fitted.intercept().is_some())
    }

    /// Leave-one-out fit statistics: PRESS ``Σ wᵢ (eᵢ / (1 − hᵢ))²``, its RMSE
    /// and the predicted R² (Q²) ``1 − PRESS / SST``.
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
    ///     ``press``, ``press_rmse``, ``loo_r_squared``, ``n`` (rows with
    ///     positive weight).
    ///
    /// Examples
    /// --------
    /// >>> model.press(X, y)["loo_r_squared"]
    fn press<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        crate::pymodels::surface::press_dict(py, fitted, x, y, None)
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("OLS"))?;
        Ok(crate::pymodels::na_action::n_removed(
            anofox_regression::solvers::FittedRegressor::result(fitted),
        ))
    }

    /// Informative repr, e.g. ``OLS(fitted=True, r_squared=0.9820, ...)``.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the regression results as a plain Python ``dict``.
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}

impl PyOLS {
    /// Wrap an already-fitted [`FittedOls`] as a `PyOLS` instance.
    ///
    /// Used by `RANSAC.inlier_fit()` to hand back the inlier-rows OLS fit as a
    /// real `OLS` object (`solve_method` is unknown for an already-fitted
    /// model, so it is left `None`).
    pub(crate) fn from_fitted(
        fitted: FittedOls,
        with_intercept: bool,
        compute_inference: bool,
        confidence_level: f64,
    ) -> Self {
        Self {
            with_intercept,
            compute_inference,
            confidence_level,
            solve_method: None,
            alias_tolerance: anofox_regression::utils::LM_ALIAS_TOLERANCE,
            rank_tolerance: 1e-10,
            na_action: None,
            fitted: Some(fitted),
        }
    }
}
