//! PyO3 wrapper for Weighted Least Squares regression.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use anofox_regression::solvers::{FittedRegressor, FittedWls, Regressor, WlsRegressor};

use crate::utils::{IntoNumpy, ToFaer};

/// Weighted Least Squares regression model.
///
/// Fits a linear model where each observation is weighted differently.
/// Useful when errors have non-constant variance (heteroscedasticity).
///
/// Parameters
/// ----------
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// compute_inference : bool, default True
///     Whether to compute statistical inference.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// alias_tolerance : float, default 1e-7
///     Relative tolerance of R `lm`'s rank-deficiency (aliasing) test. See
///     ``OLS``'s parameter of the same name.
/// solve_method : str or None, default None
///     Solver for the weighted normal equations: ``"qr"`` (default),
///     ``"svd"`` or ``"cholesky"`` (anofox-regression
///     ``WlsRegressorBuilder::solve_method``).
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
/// Notes
/// -----
/// ``hc_inference`` raises ``NotImplementedError`` for WLS because the
/// weight-correct sandwich estimator requires access to the per-observation
/// weights after fitting, which are not stored via the ``FittedRegressor``
/// trait. See ``hc_inference`` for the workaround.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import WLS
/// >>> X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
/// >>> y = np.array([2.0, 5.0, 8.0, 11.0])
/// >>> w = np.array([1.0, 2.0, 1.0, 2.0])  # higher weight on rows 2 and 4
/// >>> model = WLS().fit(X, y, w)
/// >>> model.is_fitted()
/// True
/// >>> model.coefficients
/// array([...])
#[pyclass(name = "WLS")]
pub struct PyWLS {
    with_intercept: bool,
    compute_inference: bool,
    confidence_level: f64,
    alias_tolerance: f64,
    solve_method: Option<String>,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedWls>,
}

#[pymethods]
impl PyWLS {
    #[new]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true, confidence_level=0.95, alias_tolerance=1e-7, solve_method=None, na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
        confidence_level: f64,
        alias_tolerance: f64,
        solve_method: Option<String>,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        crate::pymodels::surface::parse_solve_method(solve_method.as_deref())?;
        if !(alias_tolerance.is_finite() && alias_tolerance >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "alias_tolerance must be finite and >= 0, got {alias_tolerance}"
            )));
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            with_intercept,
            compute_inference,
            confidence_level,
            alias_tolerance,
            solve_method,
            na_action: crate::pymodels::na_action::parse("WLS", na_action.as_deref())?,
            fitted: None,
        })
    }

    /// Fit the model with sample weights.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Training data.
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    /// weights : array-like of shape (n_samples,)
    ///     Sample weights.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("WLS", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        let w_col = weights.to_faer();

        let mut builder = WlsRegressor::builder()
            .with_intercept(slf.with_intercept)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .alias_tolerance(slf.alias_tolerance)
            .weights(w_col);
        if let Some(solver) =
            crate::pymodels::surface::parse_solve_method(slf.solve_method.as_deref())?
        {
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Fitted intercept, or None when with_intercept=False.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.intercept())
    }

    /// Coefficient of determination R² (weighted).
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.r_squared())
    }

    /// Standard errors of coefficients (``None`` unless ``compute_inference=True``).
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted
            .result()
            .std_errors
            .as_ref()
            .map(|se| se.into_numpy(py)))
    }

    /// t-statistics for coefficients (``None`` unless ``compute_inference=True``).
    #[getter]
    fn t_statistics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|ts| ts.into_numpy(py)))
    }

    /// P-values for coefficient significance tests (``None`` unless ``compute_inference=True``).
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    /// Lower bounds of coefficient confidence intervals (``None`` unless
    /// ``compute_inference=True``).
    #[getter]
    fn conf_interval_lower<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted
            .result()
            .conf_interval_lower
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Upper bounds of coefficient confidence intervals (``None`` unless
    /// ``compute_inference=True``).
    #[getter]
    fn conf_interval_upper<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted
            .result()
            .conf_interval_upper
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Standard error of the intercept (``None`` unless ``compute_inference=True``).
    #[getter]
    fn intercept_std_error(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.result().intercept_std_error)
    }

    /// t-statistic for the intercept (``None`` unless ``compute_inference=True``).
    #[getter]
    fn intercept_t_statistic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.result().intercept_t_statistic)
    }

    /// P-value for the intercept (``None`` unless ``compute_inference=True``).
    #[getter]
    fn intercept_p_value(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.result().intercept_p_value)
    }

    /// Confidence interval of the intercept, as ``(lower, upper)`` (``None``
    /// unless ``compute_inference=True``).
    #[getter]
    fn intercept_conf_interval(&self) -> PyResult<Option<(f64, f64)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.result().intercept_conf_interval)
    }

    /// Compute HC (heteroskedasticity-consistent) standard errors.
    ///
    /// **Not implemented for WLS.** Always raises ``NotImplementedError``.
    ///
    /// The weight-correct sandwich estimator ``(X'WX)⁻¹(X'diag(w·e²)X)(X'WX)⁻¹``
    /// requires the stored observation weights, which are not accessible through
    /// the ``FittedRegressor`` trait after fitting.
    ///
    /// Workaround: scale ``X`` and ``y`` by ``sqrt(w_i)``, fit ``OLS`` on the scaled
    /// data, and call ``OLS.hc_inference`` on the result.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model (without intercept column).
    /// hc_type : str, default "hc1"
    ///     HC variant: "hc0", "hc1", "hc2", or "hc3". (Ignored — always raises.)
    ///
    /// Raises
    /// ------
    /// NotImplementedError
    ///     Always. WLS HC inference is not yet implemented.
    #[pyo3(signature = (x, hc_type="hc1"))]
    fn hc_inference<'py>(
        &self,
        _py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        hc_type: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        // Check the model is fitted so the error is "not fitted" rather than
        // "not implemented" when neither has happened.
        if self.fitted.is_none() {
            return Err(crate::pymodels::errors::not_fitted_err("WLS"));
        }
        // CR-03: WLS HC inference requires the weight-aware sandwich
        // (X'WX)^{-1}(X'diag(w·e²)X)(X'WX)^{-1}. `self.fitted` now stores a
        // concrete `FittedWls` (16.1-05 Task 3) so the weight vector itself is
        // reachable via `fitted.weights()`, but computing this sandwich is out
        // of this plan's scope — not implemented yet. Returning the unweighted
        // OLS sandwich would be silently wrong for heterogeneous weights — the
        // primary use case of WLS. Raise NotImplementedError so callers are not
        // misled.
        //
        // Workaround: scale X and y by sqrt(w_i), fit OLS on the scaled data,
        // and call OLS.hc_inference on the result.
        let _ = (x, hc_type);
        Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
            "WLS.hc_inference is not yet implemented: the weight-correct sandwich \
             (X'WX)^{-1}(X'diag(w·e²)X)(X'WX)^{-1} has not been wired up yet. \
             Workaround: scale X and y by sqrt(w_i), fit OLS on the scaled data, \
             and call OLS.hc_inference on the result.",
        ))
    }
    /// Variance factor ``M`` with ``Var(x0' beta) = sigma^2 x0' M x0``
    /// (``(X'WX)^-1``). ``(p+1) x (p+1)`` with an intercept (index 0), ``p x
    /// p`` without; aliased rows/columns are zero. ``None`` for fits from
    /// moments.
    fn variance_factor<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        Ok(fitted.variance_factor().as_ref().map(|m| m.into_numpy(py)))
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;

        let x_new_mat = x_new.to_faer();
        let expected = fitted.coefficients().nrows();
        if x_new_mat.ncols() != expected {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "WLS.leverage_new: x_new has {} columns but the model was fit with {} \
                 feature(s) — they must match.",
                x_new_mat.ncols(),
                expected
            )));
        }
        Ok(fitted.leverage_new(&x_new_mat).into_numpy(py))
    }

    /// Per-observation diagnostics (R ``broom::augment``): pass the training
    /// data (without the intercept column). Weights default to the fit's own
    /// weights.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model.
    /// y : array-like of shape (n_samples,)
    ///     The target values used to fit the model.
    /// weights : array-like of shape (n_samples,), optional
    ///     Prior weights. Defaults to the fit's own weights.
    /// residual_type : str, optional
    ///     ``"response"`` (default), ``"pearson"``, or ``"deviance"``.
    ///
    /// Returns
    /// -------
    /// dict
    ///     Keys: fitted, residual, resid_type, std_residual, stud_residual,
    ///     leverage, cooks_d, dffits, loo_residual, loo_fitted,
    ///     approx_loo_fitted, approx_loo_residual.
    #[pyo3(signature = (x, y, weights=None, residual_type=None))]
    fn augment<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        residual_type: Option<String>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        crate::pymodels::augment::augment_dict(py, fitted, x, y, weights, residual_type.as_deref())
    }

    /// Informative repr: class name plus key state; never panics if unfitted.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        crate::pymodels::surface::predict_se_dict(py, fitted, x, level, interval, scale)
    }

    /// Coefficient covariance matrix ``σ² (X'WX)⁻¹`` (R ``vcov``), intercept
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        Ok(fitted.vcov().as_ref().map(|m| m.into_numpy(py)))
    }

    /// Heteroskedasticity-consistent (sandwich) covariance matrix, as R
    /// ``sandwich::vcovHC(fit, type = ...)`` (weighted by the fit's prior weights).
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        let hc = crate::pymodels::surface::parse_hc(hc_type)?;
        let x_mat = x.to_faer();
        let v = fitted
            .hc_vcov(&x_mat, hc)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((&v).into_numpy(py))
    }

    /// Cluster-robust (sandwich) covariance matrix, as R
    /// ``sandwich::vcovCL(fit, cluster = ..., type = ..., cadjust = ...)`` (weighted by the fit's prior weights).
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        crate::pymodels::surface::partial_residuals_dict(py, fitted, x, y)
    }

    /// Added-variable (partial regression) plot coordinates, as
    /// ``car::avPlots`` on ``lm(y ~ x, weights = w)``: ``x_j`` and ``y`` each
    /// regressed on the other columns (and the intercept) (weighted by the fit's prior weights); the slope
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        crate::pymodels::surface::added_variable_dict(
            py,
            x,
            y,
            Some(fitted.weights()),
            fitted.intercept().is_some(),
        )
    }

    /// Leave-one-out fit statistics: PRESS ``Σ wᵢ (eᵢ / (1 − hᵢ))²``, its RMSE
    /// and the predicted R² (Q²) ``1 − PRESS / SST`` (weighted by the fit's prior weights).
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        crate::pymodels::surface::press_dict(py, fitted, x, y, None)
    }

    /// Adjusted R² (weighted, R ``summary(lm(weights=))$adj.r.squared``).
    #[getter]
    fn adj_r_squared(&self) -> PyResult<f64> {
        Ok(self.get()?.result().adj_r_squared)
    }

    /// Residual variance ``σ²`` (weighted RSS / residual d.f.).
    #[getter]
    fn mse(&self) -> PyResult<f64> {
        Ok(self.get()?.result().mse)
    }

    /// Residual standard error ``σ`` (R ``sigma(lm)``).
    #[getter]
    fn rmse(&self) -> PyResult<f64> {
        Ok(self.get()?.result().rmse)
    }

    /// F-statistic of the overall regression.
    #[getter]
    fn f_statistic(&self) -> PyResult<f64> {
        Ok(self.get()?.result().f_statistic)
    }

    /// p-value of the F-statistic.
    #[getter]
    fn f_pvalue(&self) -> PyResult<f64> {
        Ok(self.get()?.result().f_pvalue)
    }

    /// Akaike information criterion (R ``AIC(lm(weights=))``).
    #[getter]
    fn aic(&self) -> PyResult<f64> {
        Ok(self.get()?.result().aic)
    }

    /// Bayesian information criterion (R ``BIC(lm(weights=))``).
    #[getter]
    fn bic(&self) -> PyResult<f64> {
        Ok(self.get()?.result().bic)
    }

    /// Log-likelihood (R ``logLik(lm(weights=))``).
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.get()?.result().log_likelihood)
    }

    /// Response residuals ``y - ŷ`` (unweighted, R ``residuals(lm)``).
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.get()?.result().residuals_expanded().into_numpy(py))
    }

    /// Fitted values ``ŷ``.
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.get()?.result().fitted_expanded().into_numpy(py))
    }

    /// Number of observations used in the fit.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        Ok(self.get()?.result().n_observations)
    }

    /// Number of estimated parameters (including the intercept).
    #[getter]
    fn n_parameters(&self) -> PyResult<usize> {
        Ok(self.get()?.result().n_parameters)
    }

    /// The observation weights of the fit (anofox-regression
    /// ``FittedWls::weights``).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.get()?.weights().into_numpy(py))
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))?;
        Ok(crate::pymodels::na_action::n_removed(
            anofox_regression::solvers::FittedRegressor::result(fitted),
        ))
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

impl PyWLS {
    fn get(&self) -> PyResult<&FittedWls> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("WLS"))
    }
}
