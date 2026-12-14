//! PyO3 wrapper for Gamma regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use anofox_regression::solvers::IterativeFit;
use anofox_regression::solvers::{FittedGamma, FittedRegressor, GammaRegressor, Regressor};

use crate::pymodels::glm_common::{predict_eta, predict_mu};
use crate::utils::{IntoNumpy, ToFaer};

/// Gamma GLM regression model.
///
/// Fits a Gamma generalized linear model with a log link via IRLS. The Gamma
/// distribution is appropriate for continuous, strictly positive response variables
/// where the variance scales as the square of the mean (Var[Y] = φ · μ²).
///
/// Parameters
/// ----------
/// with_intercept : bool, default True
///     Whether to include an intercept term in the model.
/// max_iter : int, default 25
///     Maximum number of IRLS iterations.
/// tol : float, default 1e-8
///     Convergence tolerance for the IRLS algorithm.
/// lambda_ : float, default 0.0
///     L2 regularisation strength (0.0 = no regularisation).
/// compute_inference : bool, default True
///     Whether to compute statistical inference.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// link_power : float, optional
///     Power link ``η = μ^q`` (``q = 0`` is log, the default; ``-1`` is the
///     canonical inverse link, ``1`` identity), as R ``Gamma(link = )``.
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
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import Gamma
/// >>> X = np.random.randn(100, 2)
/// >>> y = np.exp(X @ np.array([1.0, -0.5]) + 0.1 * np.random.randn(100))
/// >>> model = Gamma().fit(X, y)
/// >>> model.is_fitted()
/// True
/// >>> preds = model.predict(X)
/// >>> preds.shape
/// (100,)
#[pyclass(name = "Gamma")]
pub struct PyGamma {
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    lambda_: f64,
    compute_inference: bool,
    confidence_level: f64,
    link_power: Option<f64>,
    error_on_non_convergence: bool,
    na_action: Option<anofox_regression::core::NaAction>,
    fitted: Option<FittedGamma>,
}

#[pymethods]
impl PyGamma {
    #[new]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, max_iter=25, tol=1e-8, lambda_=0.0, compute_inference=true, confidence_level=0.95, link_power=None, error_on_non_convergence=true, na_action=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iter: usize,
        tol: f64,
        lambda_: f64,
        compute_inference: bool,
        confidence_level: f64,
        link_power: Option<f64>,
        error_on_non_convergence: bool,
        na_action: Option<String>,
    ) -> PyResult<Self> {
        if let Some(q) = link_power {
            if !q.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "link_power must be finite, got {q}"
                )));
            }
        }
        if !(confidence_level > 0.0 && confidence_level < 1.0) {
            return Err(PyValueError::new_err(format!(
                "confidence_level must be in (0, 1), got {confidence_level}"
            )));
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            with_intercept,
            max_iter,
            tol,
            lambda_,
            compute_inference,
            confidence_level,
            link_power,
            error_on_non_convergence,
            na_action: crate::pymodels::na_action::parse("Gamma", na_action.as_deref())?,
            fitted: None,
        })
    }

    /// Fit the Gamma GLM to training data.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    /// y : numpy.ndarray of shape (n_samples,)
    ///     Response vector. All values must be strictly positive.
    /// weights : numpy.ndarray of shape (n_samples,), optional
    ///     Prior (frequency / precision) weights, as R ``glm(weights = )``.
    ///     Non-negative; rows with weight 0 do not contribute.
    /// offset : numpy.ndarray of shape (n_samples,), optional
    ///     Offset on the linear predictor, ``η = Xβ + offset``.
    ///
    /// Returns
    /// -------
    /// self
    ///     The fitted model (enables method chaining).
    #[pyo3(signature = (x, y, weights=None, offset=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("Gamma", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        let w_col = crate::pymodels::surface::prior_weights("Gamma", weights, y_col.nrows())?;
        let o_col = crate::pymodels::glm_common::offset_col("Gamma.fit", offset, y_col.nrows())?;

        let mut builder = GammaRegressor::builder()
            .with_intercept(slf.with_intercept)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol)
            .lambda(slf.lambda_)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .error_on_non_convergence(slf.error_on_non_convergence);
        if let Some(w) = w_col {
            builder = builder.weights(w);
        }
        if let Some(o) = o_col {
            builder = builder.offset(o);
        }
        if let Some(q) = slf.link_power {
            builder = builder.link_power(q);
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

    /// Predict response-scale values (μ = exp(η)) for new data.
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    /// offset : numpy.ndarray of shape (n_samples,), optional
    ///     Offset for the new rows (``η = Xβ + offset``); omitted means 0.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    ///     Predicted values on the response scale.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        let x_mat = x.to_faer();
        let predictions = predict_mu(fitted, &x_mat, offset)?;

        Ok(predictions.into_numpy(py))
    }

    /// Predict the linear predictor η = X·β + intercept.
    ///
    /// For a Gamma GLM with log link: μ = exp(η).
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    ///     Feature matrix. Must be float64.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    ///     Linear predictor values on the link scale.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        let x_mat = x.to_faer();
        Ok(predict_eta(fitted, &x_mat, offset)?.into_numpy(py))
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Fitted intercept, or None when with_intercept=False.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.intercept())
    }

    /// Standard errors of the slope coefficients, or None when inference is disabled.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted
            .result()
            .std_errors
            .as_ref()
            .map(|se| se.into_numpy(py)))
    }

    /// P-values for the slope coefficients, or None when inference is disabled.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    /// t statistics for the slope coefficients, or None when inference is disabled.
    #[getter]
    fn t_statistics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|ts| ts.into_numpy(py)))
    }

    /// Lower bounds of coefficient confidence intervals, or None when inference is disabled.
    #[getter]
    fn conf_interval_lower<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted
            .result()
            .conf_interval_lower
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Upper bounds of coefficient confidence intervals, or None when inference is disabled.
    #[getter]
    fn conf_interval_upper<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted
            .result()
            .conf_interval_upper
            .as_ref()
            .map(|ci| ci.into_numpy(py)))
    }

    /// Standard error of the intercept, or None when inference is disabled.
    #[getter]
    fn intercept_std_error(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.result().intercept_std_error)
    }

    /// t statistic for the intercept (R ``summary.glm``).
    #[getter]
    fn intercept_t_statistic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.result().intercept_t_statistic)
    }

    /// P-value for the intercept, or None when inference is disabled.
    #[getter]
    fn intercept_p_value(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.result().intercept_p_value)
    }

    /// Confidence interval of the intercept at ``confidence_level`` (R
    /// ``confint.default``), as ``(lower, upper)``, or None when inference is disabled.
    #[getter]
    fn intercept_conf_interval(&self) -> PyResult<Option<(f64, f64)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.result().intercept_conf_interval)
    }

    /// Akaike Information Criterion.
    #[getter]
    fn aic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(Some(fitted.result().aic))
    }

    /// Bayesian Information Criterion.
    #[getter]
    fn bic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(Some(fitted.result().bic))
    }

    /// Whether the IRLS algorithm converged within max_iter iterations.
    ///
    /// Returns False only when error_on_non_convergence=False and IRLS
    /// exhausted max_iter without meeting the tolerance threshold.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;

        Ok(fitted.converged())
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
    /// reduced : Gamma
    ///     A fitted ``Gamma`` on the same rows whose predictors are a subset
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
        let red = reduced
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
        let f = fitted.inner().family();
        crate::pymodels::glm_common::family_dict(
            py,
            "gamma",
            f.link_name(),
            &[("link_power", f.link_power)],
        )
    }

    /// Working residuals ``(y − μ) g'(μ)`` (R ``residuals(glm, type = "working")``).
    #[getter]
    fn working_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
        Ok(crate::pymodels::glm_common::weights_numpy(
            py,
            crate::pymodels::glm_common::ClassicGlm::glm_prior_weights(fitted),
        ))
    }

    /// Pearson residuals ``√w (y − μ)/√V(μ)`` (R ``residuals(glm, type = "pearson")``).
    #[getter]
    fn pearson_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Gamma"))?;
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
