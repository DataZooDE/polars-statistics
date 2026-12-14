//! PyO3 wrapper for Tweedie regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use anofox_regression::solvers::{FittedRegressor, FittedTweedie, Regressor, TweedieRegressor};

use crate::pymodels::glm_common::{predict_eta, predict_mu};
use crate::utils::{IntoNumpy, ToFaer};

/// Tweedie regression model.
///
/// Flexible GLM that covers Gaussian, Poisson, Gamma, and Inverse Gaussian
/// distributions through the variance power parameter.
///
/// Variance function: Var[Y] = φ * μ^var_power
///
/// Special cases:
/// - var_power=0: Normal/Gaussian
/// - var_power=1: Poisson-like
/// - var_power=2: Gamma
/// - var_power=3: Inverse Gaussian
/// - 1 < var_power < 2: Compound Poisson-Gamma (good for zero-inflated data)
///
/// Parameters
/// ----------
/// var_power : float, default 1.5
///     Variance power parameter. `aic`/`bic` are NaN unless this is one of
///     0, 1, 2, or 3 — other powers (including the default 1.5) have no
///     closed-form Tweedie density, so the log-likelihood cannot be computed.
///     Coefficients and standard errors are unaffected.
/// link_power : float, optional
///     Link power. If None, uses canonical link.
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// max_iter : int, default 100
///     Maximum number of IRLS iterations.
/// tol : float, default 1e-8
///     Convergence tolerance.
/// compute_inference : bool, default True
///     Whether to compute statistical inference.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// error_on_non_convergence : bool, default True
///     ``True`` raises when IRLS does not converge within ``max_iter``;
///     ``False`` keeps the last iterate and sets :attr:`converged` to ``False``.
/// na_action : {"omit", "exclude", "fail", "pass"}, optional
///     Handling of rows of ``X`` / ``y`` with NaN, as R ``na.action``
///     (anofox-regression ``NaAction``). ``None`` keeps the default,
///     ``"omit"``: fit the complete cases. ``"exclude"`` fits the same rows
///     but pads ``residuals`` / ``fitted_values`` (and the GLM residual
///     accessors) back to the input length with NaN (``na.exclude``);
///     ``"fail"`` raises on any NaN; ``"pass"`` hands NaN to the solver.
///     Rows cannot be dropped when ``weights`` or ``offset`` are given:
///     with NaN present that raises (clean all inputs first).
#[pyclass(name = "Tweedie")]
pub struct PyTweedie {
    var_power: f64,
    link_power: Option<f64>,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    lambda_: f64,
    compute_inference: bool,
    confidence_level: f64,
    error_on_non_convergence: bool,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedTweedie>,
}

fn check_confidence_level(confidence_level: f64) -> PyResult<()> {
    if !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(PyValueError::new_err(format!(
            "confidence_level must be in (0, 1), got {confidence_level}"
        )));
    }
    Ok(())
}

#[pymethods]
impl PyTweedie {
    #[new]
    #[pyo3(signature = (var_power=1.5, link_power=None, add_intercept=None, with_intercept=None, max_iter=100, tol=1e-8, lambda_=0.0, compute_inference=true, confidence_level=0.95, error_on_non_convergence=true, na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        var_power: f64,
        link_power: Option<f64>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iter: usize,
        tol: f64,
        lambda_: f64,
        compute_inference: bool,
        confidence_level: f64,
        error_on_non_convergence: bool,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        check_confidence_level(confidence_level)?;
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            var_power,
            link_power,
            with_intercept,
            max_iter,
            tol,
            lambda_,
            compute_inference,
            confidence_level,
            error_on_non_convergence,
            na_action: crate::pymodels::na_action::parse("Tweedie", na_action.as_deref())?,
            fitted: None,
        })
    }

    /// Create a Gaussian (Normal) Tweedie model (var_power=0).
    #[staticmethod]
    #[pyo3(signature = (with_intercept=true, max_iter=100, tol=1e-8, lambda_=0.0, compute_inference=true, confidence_level=0.95))]
    #[allow(clippy::too_many_arguments)]
    fn gaussian(
        with_intercept: bool,
        max_iter: usize,
        tol: f64,
        lambda_: f64,
        compute_inference: bool,
        confidence_level: f64,
    ) -> PyResult<Self> {
        check_confidence_level(confidence_level)?;
        Ok(Self {
            var_power: 0.0,
            link_power: Some(1.0),
            with_intercept,
            max_iter,
            tol,
            lambda_,
            compute_inference,
            confidence_level,
            error_on_non_convergence: true,
            na_action: None,
            fitted: None,
        })
    }

    /// Create a Gamma Tweedie model (var_power=2).
    #[staticmethod]
    #[pyo3(signature = (with_intercept=true, max_iter=100, tol=1e-8, lambda_=0.0, compute_inference=true, confidence_level=0.95))]
    #[allow(clippy::too_many_arguments)]
    fn gamma(
        with_intercept: bool,
        max_iter: usize,
        tol: f64,
        lambda_: f64,
        compute_inference: bool,
        confidence_level: f64,
    ) -> PyResult<Self> {
        check_confidence_level(confidence_level)?;
        Ok(Self {
            var_power: 2.0,
            link_power: Some(0.0),
            with_intercept,
            max_iter,
            tol,
            lambda_,
            compute_inference,
            confidence_level,
            error_on_non_convergence: true,
            na_action: None,
            fitted: None,
        })
    }

    /// Create an Inverse Gaussian Tweedie model (var_power=3).
    #[staticmethod]
    #[pyo3(signature = (with_intercept=true, max_iter=100, tol=1e-8, lambda_=0.0, compute_inference=true, confidence_level=0.95))]
    #[allow(clippy::too_many_arguments)]
    fn inverse_gaussian(
        with_intercept: bool,
        max_iter: usize,
        tol: f64,
        lambda_: f64,
        compute_inference: bool,
        confidence_level: f64,
    ) -> PyResult<Self> {
        check_confidence_level(confidence_level)?;
        Ok(Self {
            var_power: 3.0,
            link_power: Some(0.0),
            with_intercept,
            max_iter,
            tol,
            lambda_,
            compute_inference,
            confidence_level,
            error_on_non_convergence: true,
            na_action: None,
            fitted: None,
        })
    }

    /// Fit the Tweedie GLM.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    /// y : numpy.ndarray of shape (n_samples,)
    ///     Non-negative response vector.
    /// weights : numpy.ndarray of shape (n_samples,), optional
    ///     Prior (frequency / precision) weights, as R ``glm(weights = )``.
    ///     Non-negative; rows with weight 0 do not contribute.
    /// offset : numpy.ndarray of shape (n_samples,), optional
    ///     Offset on the linear predictor, ``η = Xβ + offset``.
    ///
    /// Returns
    /// -------
    /// self
    ///     The fitted model.
    #[pyo3(signature = (x, y, weights=None, offset=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("Tweedie", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        let w_col = crate::pymodels::surface::prior_weights("Tweedie", weights, y_col.nrows())?;
        let o_col = crate::pymodels::glm_common::offset_col("Tweedie.fit", offset, y_col.nrows())?;

        let mut builder = TweedieRegressor::builder()
            .var_power(slf.var_power)
            .with_intercept(slf.with_intercept)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol)
            .lambda(slf.lambda_)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .error_on_non_convergence(slf.error_on_non_convergence);

        if let Some(o) = o_col {
            builder = builder.offset(o);
        }
        if let Some(lp) = slf.link_power {
            builder = builder.link_power(lp);
        }
        if let Some(w) = w_col {
            builder = builder.weights(w);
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

    /// Predicted means; ``offset`` (optional) enters ``η = Xβ + offset``.
    #[pyo3(signature = (x, offset=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        let x_mat = x.to_faer();
        let predictions = predict_mu(fitted, &x_mat, offset)?;

        Ok(predictions.into_numpy(py))
    }

    /// Linear predictor ``η = Xβ + offset`` on the link scale.
    #[pyo3(signature = (x, offset=None))]
    fn predict_eta<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(predict_eta(fitted, &x.to_faer(), offset)?.into_numpy(py))
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.intercept())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted
            .result()
            .std_errors
            .as_ref()
            .map(|se| se.into_numpy(py)))
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    /// Wald/t statistics for coefficients (``None`` unless ``compute_inference=True``).
    #[getter]
    fn t_statistics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|ts| ts.into_numpy(py)))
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.result().intercept_std_error)
    }

    /// Wald/t statistic of the intercept (R ``summary.glm``).
    #[getter]
    fn intercept_t_statistic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.result().intercept_t_statistic)
    }

    /// P-value for the intercept (``None`` unless ``compute_inference=True``).
    #[getter]
    fn intercept_p_value(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.result().intercept_p_value)
    }

    /// Confidence interval of the intercept at ``confidence_level`` (R
    /// ``confint.default``), as ``(lower, upper)`` (``None`` unless
    /// ``compute_inference=True``).
    #[getter]
    fn intercept_conf_interval(&self) -> PyResult<Option<(f64, f64)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(fitted.result().intercept_conf_interval)
    }

    /// Akaike Information Criterion.
    ///
    /// NaN unless `var_power` is one of 0, 1, 2, or 3 — other powers have no
    /// closed-form Tweedie density, so the log-likelihood (and therefore AIC)
    /// cannot be computed.
    #[getter]
    fn aic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(Some(fitted.result().aic))
    }

    /// Bayesian Information Criterion.
    ///
    /// NaN unless `var_power` is one of 0, 1, 2, or 3 — other powers have no
    /// closed-form Tweedie density, so the log-likelihood (and therefore BIC)
    /// cannot be computed.
    #[getter]
    fn bic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;

        Ok(Some(fitted.result().bic))
    }

    #[getter]
    fn var_power_value(&self) -> f64 {
        self.var_power
    }

    /// Per-observation diagnostics of the fit (R ``broom::augment``; deviance
    /// residuals by default, ``residual_type="pearson"`` / ``"response"``
    /// also available); pass the training data.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix used to fit the model.
    /// y : array-like of shape (n_samples,)
    ///     The target values used to fit the model.
    /// residual_type : str, optional
    ///     ``"deviance"`` (default), ``"pearson"``, or ``"response"``.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::augment::augment_dict(py, fitted, x, y, None, residual_type.as_deref())
    }

    /// Cluster-robust (sandwich) covariance matrix, as R
    /// ``sandwich::vcovCL(glm(...), cluster = ..., type = ..., cadjust = ...)``
    /// (anofox-regression ``glm_cluster_vcov`` at the fitted means; the
    /// dispersion cancels).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The feature matrix the model was fitted to (no intercept column).
    /// y : array-like of shape (n_samples,)
    ///     The response the model was fitted to.
    /// clusters : array-like of int
    ///     Cluster labels: 1-D for one clustering dimension, or 2-D
    ///     ``(n_samples, d)`` for multi-way clustering (Cameron–Gelbach–Miller
    ///     inclusion–exclusion). Any integer labels; they are re-coded. Rows
    ///     the fit dropped (``na_action``) are dropped here too.
    /// cluster_type : str, default "hc0"
    ///     Meat variant (``vcovCL`` ``type``): ``"hc0"`` (``vcovCL``'s default
    ///     for GLMs) or ``"hc1"`` (``(n − 1)/(n − k)``). HC2 / HC3 are linear
    ///     models only.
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
    /// >>> V = model.cluster_vcov(X, y, firm_id)
    /// >>> V2 = model.cluster_vcov(X, y, np.c_[firm_id, year_id])   # two-way
    #[pyo3(signature = (x, y, clusters, cluster_type="hc0", cadjust=true))]
    fn cluster_vcov<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        clusters: &Bound<'py, PyAny>,
        cluster_type: &str,
        cadjust: bool,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::glm_common::cluster_vcov_numpy(
            py,
            fitted,
            self.with_intercept,
            x,
            y,
            clusters,
            cluster_type,
            cadjust,
        )
    }

    /// Likelihood-ratio test of a nested ``reduced`` fit against this one,
    /// as R ``anova(reduced, full, test = "LRT")`` (anofox-regression
    /// ``lr_test``): ``(D_reduced − D_full) / φ_full`` (Pearson dispersion of this fit).
    ///
    /// Parameters
    /// ----------
    /// reduced : Tweedie
    ///     A fitted ``Tweedie`` on the same rows whose predictors are a subset
    ///     of this model's.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``statistic``, ``df`` (difference in parameter counts) and
    ///     ``p_value`` (χ²).
    fn lr_test<'py>(
        &self,
        py: Python<'py>,
        reduced: PyRef<'py, Self>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let full = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        let red = reduced
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        use crate::pymodels::glm_common::ClassicGlm;
        crate::pymodels::glm_common::lr_test_dict(py, full.glm_likelihood(), red.glm_likelihood())
    }

    /// Model likelihood-ratio χ² against the intercept-only (null) model
    /// on ``k − 1`` d.f. (the "Model L.R." of ``rms``; anofox-regression
    /// ``model_lr_test``).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``statistic``, ``df`` and ``p_value``.
    fn model_lr_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        use crate::pymodels::glm_common::ClassicGlm;
        crate::pymodels::glm_common::model_lr_dict(py, fitted.glm_likelihood())
    }

    /// Profile-likelihood confidence intervals of the coefficients, as R
    /// ``confint(glm(...), level = level)`` (R >= 4.4; ``MASS::confint.glm``
    /// before; anofox-regression ``profile_confint``). The model is refitted
    /// by IRLS on ``x`` / ``y`` (same family and link, the fit's prior
    /// weights, the given offset; no ``lambda_`` penalty) (Pearson-estimated dispersion, profiled on the ``t`` scale as R). A bound
    /// the profiling grid does not reach is NaN (R's ``NA``).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The training feature matrix (finite).
    /// y : array-like of shape (n_samples,)
    ///     The training response (finite).
    /// level : float, default 0.95
    ///     Confidence level.
    /// offset : numpy.ndarray of shape (n_samples,), optional
    ///     The offset the model was fitted with.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(p+1, 2)`` lower / upper bounds, intercept first when fitted.
    #[pyo3(signature = (x, y, level=0.95, offset=None))]
    fn profile_confint<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        level: f64,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::glm_common::profile_confint_numpy(
            py,
            fitted,
            self.with_intercept,
            x,
            y,
            offset,
            level,
        )
    }

    /// Rao score test for adding the columns ``x_add`` to this model,
    /// evaluated at this (reduced) model only (anofox-regression
    /// ``glm_score_test``). ``statistic`` / ``p_value`` are R
    /// ``anova(fit, fit_with_x_add, test = "Rao")`` (χ² scaled by the larger
    /// model's dispersion); ``z`` holds the per-column statistics of
    /// ``statmod::glm.scoretest`` (this model's dispersion).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     The training feature matrix (finite).
    /// y : array-like of shape (n_samples,)
    ///     The training response (finite).
    /// x_add : array-like of shape (n_samples, q)
    ///     Candidate columns to add.
    /// offset : numpy.ndarray of shape (n_samples,), optional
    ///     The offset the model was fitted with.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``statistic``, ``df`` (= q), ``p_value`` and ``z`` (list).
    #[pyo3(signature = (x, y, x_add, offset=None))]
    fn score_test<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        x_add: PyReadonlyArray2<'py, f64>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::glm_common::score_test_dict(
            py,
            fitted,
            self.with_intercept,
            x,
            y,
            x_add,
            offset,
        )
    }

    /// Wald χ² test of the linear hypothesis ``H0: C β = r`` on the
    /// coefficients (intercept first when fitted), as
    /// ``car::linearHypothesis(fit, C, r)`` (anofox-regression
    /// ``wald_test``).
    ///
    /// Parameters
    /// ----------
    /// contrast : numpy.ndarray of shape (q, p+1)
    ///     Contrast matrix ``C`` (2-D; one row per hypothesis).
    /// rhs : numpy.ndarray of shape (q,), optional
    ///     Right-hand side ``r`` (default 0).
    /// vcov : numpy.ndarray of shape (p+1, p+1), optional
    ///     Covariance to use instead of :meth:`vcov`, e.g.
    ///     :meth:`cluster_vcov` for a cluster-robust Wald test.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``statistic`` (Wald χ²), ``df`` (= q), ``p_value``, and
    ///     ``f_statistic`` / ``df_residual`` (``None``: χ² test).
    #[pyo3(signature = (contrast, rhs=None, vcov=None))]
    fn wald_test<'py>(
        &self,
        py: Python<'py>,
        contrast: PyReadonlyArray2<'py, f64>,
        rhs: Option<PyReadonlyArray1<'py, f64>>,
        vcov: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::glm_common::glm_wald_dict(py, fitted, contrast, rhs, vcov)
    }

    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Predictions with standard errors and intervals (R ``predict.glm(se.fit = TRUE, type = ...)``;
    /// intervals are ``linkinv(eta ∓ z·se_link)``).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     New data (same feature columns as the fit, no intercept column).
    /// level : float, default 0.95
    ///     Interval level in (0, 1).
    /// interval : str, default "confidence"
    ///     Only ``"confidence"`` is defined for GLMs; ``"prediction"`` raises.
    /// scale : str, default "response"
    ///     ``"response"`` (mean, delta-method SE, interval mapped through the
    ///     inverse link) or ``"link"`` (linear predictor).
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        crate::pymodels::surface::predict_se_dict(py, fitted, x, level, interval, scale)
    }

    /// Coefficient covariance matrix ``φ̂ (XᵀWX)⁻¹`` (R ``vcov(glm)``),
    /// intercept first when fitted; zero rows/columns for aliased columns.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray or None
    ///     ``(p+1, p+1)`` with an intercept, ``(p, p)`` without; ``None``
    ///     unless ``compute_inference=True``.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, numpy::PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::glm_common::vcov_numpy(
            py,
            crate::pymodels::glm_common::ClassicGlm::glm_vcov(fitted),
        ))
    }

    /// Error family of the fit: ``name``, ``link`` and family parameters.
    #[getter]
    fn family<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        let f = fitted.family();
        crate::pymodels::glm_common::family_dict(
            py,
            "tweedie",
            f.link_name(),
            &[("var_power", f.var_power), ("link_power", f.link_power)],
        )
    }

    /// Working residuals ``(y − μ) g'(μ)`` (R ``residuals(glm, type = "working")``).
    #[getter]
    fn working_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::na_action::pad(
            anofox_regression::solvers::FittedRegressor::result(fitted),
            &crate::pymodels::glm_common::ClassicGlm::glm_working(fitted),
        )
        .into_numpy(py))
    }

    /// Prior weights the model was fitted with (``None``: all 1).
    #[getter]
    fn prior_weights<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::glm_common::weights_numpy(
            py,
            crate::pymodels::glm_common::ClassicGlm::glm_prior_weights(fitted),
        ))
    }

    /// Whether IRLS converged (``False`` only with
    /// ``error_on_non_convergence=False``).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::glm_common::ClassicGlm::glm_converged(
            fitted,
        ))
    }

    /// Pearson residuals ``√w (y − μ)/√V(μ)`` (R ``residuals(glm, type = "pearson")``).
    #[getter]
    fn pearson_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::na_action::pad(
            anofox_regression::solvers::FittedRegressor::result(fitted),
            &crate::pymodels::glm_common::ClassicGlm::glm_pearson(fitted),
        )
        .into_numpy(py))
    }

    /// Deviance residuals (R ``residuals(glm, type = "deviance")``).
    #[getter]
    fn deviance_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(crate::pymodels::na_action::pad(
            anofox_regression::solvers::FittedRegressor::result(fitted),
            &crate::pymodels::glm_common::ClassicGlm::glm_deviance(fitted),
        )
        .into_numpy(py))
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Tweedie"))?;
        Ok(anofox_regression::solvers::FittedRegressor::result(fitted)
            .fitted_expanded()
            .into_numpy(py))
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
