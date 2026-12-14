//! PyO3 wrapper for Quantile regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::solvers::quantile_inference::{
    quantile_process, QuantileInference, QuantileSe,
};
use anofox_regression::solvers::{FittedQuantile, FittedRegressor, QuantileRegressor, Regressor};

use crate::utils::{IntoNumpy, ToFaer};

/// Quantile Regression model.
///
/// Estimates conditional quantiles of the response variable using IRLS
/// (Iteratively Reweighted Least Squares). Provides robust regression
/// that is less sensitive to outliers than OLS.
///
/// Parameters
/// ----------
/// tau : float, default 0.5
///     The quantile to estimate (must be between 0 and 1).
///     0.5 corresponds to median regression.
/// with_intercept : bool, default True
///     Whether to include an intercept term in the model.
/// max_iterations : int, default 100
///     Maximum number of IRLS iterations.
/// tolerance : float, default 1e-6
///     Convergence tolerance for IRLS.
/// alpha : float, default 0.0
///     L1 penalty on the slopes (intercept unpenalized): minimises
///     ``(1/Σw) Σ wᵢ ρ_τ(rᵢ) + alpha ‖β‖₁``, scikit-learn's
///     ``QuantileRegressor(alpha=...)`` objective, solved exactly as a linear
///     program (penalized slopes can be exactly 0). ``0`` is the unpenalized
///     ``quantreg::rq`` fit.
/// epsilon : float, default 1e-6
///     Smoothing constant of the IRLS weights ``1 / max(|r|, epsilon)`` used
///     to warm-start the exact simplex solution (anofox-regression
///     ``QuantileRegressorBuilder::epsilon``).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import Quantile
/// >>>
/// >>> X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
/// >>> y = np.array([6, 8, 9, 11])
/// >>>
/// >>> # Median regression (tau=0.5)
/// >>> model = Quantile(tau=0.5)
/// >>> model.fit(X, y)
/// >>> model.coefficients
/// array([1., 2.])
#[pyclass(name = "Quantile")]
pub struct PyQuantile {
    tau: f64,
    with_intercept: bool,
    max_iterations: usize,
    tolerance: f64,
    alpha: f64,
    epsilon: f64,
    fitted: Option<FittedQuantile>,
    /// Coefficient table of the last `inference` call (for `predict_interval`).
    inference: Option<QuantileInference>,
}

#[pymethods]
impl PyQuantile {
    /// Create a new Quantile regression model.
    #[new]
    #[pyo3(signature = (tau=0.5, add_intercept=None, with_intercept=None, max_iterations=100, tolerance=1e-6, alpha=0.0, epsilon=1e-6))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        tau: f64,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iterations: usize,
        tolerance: f64,
        alpha: f64,
        epsilon: f64,
    ) -> PyResult<Self> {
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "epsilon must be finite and > 0, got {epsilon}"
            )));
        }
        if !(alpha.is_finite() && alpha >= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "alpha must be finite and >= 0, got {alpha}"
            )));
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            tau,
            with_intercept,
            max_iterations,
            tolerance,
            alpha,
            epsilon,
            fitted: None,
            inference: None,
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
    /// weights : array-like of shape (n_samples,), optional
    ///     Observation weights (non-negative).
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted model.
    #[pyo3(signature = (x, y, weights=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("Quantile", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        let w_col = crate::pymodels::surface::prior_weights("Quantile", weights, y_col.nrows())?;

        let mut builder = QuantileRegressor::builder()
            .tau(slf.tau)
            .with_intercept(slf.with_intercept)
            .max_iterations(slf.max_iterations)
            .tolerance(slf.tolerance)
            .alpha(slf.alpha)
            .epsilon(slf.epsilon);
        if let Some(w) = w_col {
            builder = builder.weights(w);
        }
        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        slf.inference = None;
        Ok(slf)
    }

    /// Predict using the quantile regression model.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Coefficient inference of the fit, as ``quantreg::summary.rq(se = ...)``
    /// (anofox-regression ``FittedQuantile::inference``). The result is kept
    /// for :meth:`predict_interval`.
    ///
    /// Parameters
    /// ----------
    /// x, y : numpy.ndarray
    ///     The data the model was fitted on.
    /// se : {"nid", "iid", "boot"}, default "nid"
    ///     ``"iid"``: ``τ(1−τ) s² (XᵀX)⁻¹`` with the sparsity ``s`` from the
    ///     ordered residuals; ``"nid"``: Hendricks–Koenker sandwich with the
    ///     Hall–Sheather bandwidth; ``"boot"``: ``(x, y)``-pair bootstrap with
    ///     ``n_boot`` resamples drawn from ``seed`` (draws differ from R's).
    /// level : float, default 0.95
    ///     Level of ``conf_low`` / ``conf_high`` (``estimate ± t_{n−k} · se``).
    /// n_boot : int, default 200
    ///     Bootstrap replications (``se="boot"`` only).
    /// seed : int, default 0
    ///     Bootstrap seed (``se="boot"`` only).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``estimate``, ``std_error``, ``statistic``, ``p_value``,
    ///     ``conf_low``, ``conf_high`` (arrays, intercept first),
    ///     ``covariance`` (``k x k``), ``df_residual``, ``bandwidth``,
    ///     ``sparsity`` (``iid`` only), ``n_boot``, ``se``, ``tau``, ``level``.
    ///
    /// Weighted or L1-penalized (``alpha > 0``) fits raise ``ValueError``.
    #[pyo3(signature = (x, y, se="nid", level=0.95, n_boot=200, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn inference<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        se: &str,
        level: f64,
        n_boot: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;
        crate::pymodels::errors::validate_xy("Quantile.inference", &x, &y)?;
        let se_type = parse_se(se, n_boot, seed)?;
        let inf = fitted
            .inference(&x.to_faer(), &y.to_faer(), se_type, level)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = inference_dict(py, &inf, se)?;
        self.inference = Some(inf);
        Ok(d)
    }

    /// Confidence intervals for the conditional ``τ``-quantile at new rows,
    /// as ``quantreg::predict.rq(interval = "confidence")``:
    /// ``x₀ᵀβ̂ ± t_{n−k} √(x₀ᵀ Σ x₀)`` with the covariance ``Σ`` of the last
    /// :meth:`inference` call (anofox-regression
    /// ``QuantileInference::predict_interval``).
    ///
    /// Parameters
    /// ----------
    /// x : numpy.ndarray of shape (n_samples, n_features)
    /// level : float, default 0.95
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``fit``, ``se``, ``lower``, ``upper`` (arrays).
    #[pyo3(signature = (x, level=0.95))]
    fn predict_interval<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.fitted.is_none() {
            return Err(crate::pymodels::errors::not_fitted_err("Quantile"));
        }
        let inf = self.inference.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "Quantile.predict_interval needs the coefficient covariance: call \
                 inference(x, y, se=...) first",
            )
        })?;
        let p = inf
            .predict_interval(&x.to_faer(), level)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("fit", (&p.fit).into_numpy(py))?;
        d.set_item("se", (&p.se).into_numpy(py))?;
        d.set_item("lower", (&p.lower).into_numpy(py))?;
        d.set_item("upper", (&p.upper).into_numpy(py))?;
        Ok(d)
    }

    /// The regression-quantile process: one fit per ``τ`` in ``taus`` with
    /// this model's ``with_intercept`` (``quantreg::rq(y ~ x, tau = taus)``),
    /// with standard errors and confidence limits when ``se`` is given
    /// (anofox-regression ``quantile_inference::quantile_process``). Does not
    /// need or change a fit.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``taus`` (array) and ``estimate``, ``std_error``, ``statistic``,
    ///     ``p_value``, ``conf_low``, ``conf_high`` (``len(taus) x k`` arrays,
    ///     intercept first; NaN except ``estimate`` without ``se``).
    #[pyo3(signature = (x, y, taus, se=None, level=0.95, n_boot=200, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn process<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        taus: Vec<f64>,
        se: Option<&str>,
        level: f64,
        n_boot: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::pymodels::errors::validate_xy("Quantile.process", &x, &y)?;
        let se_type = se.map(|s| parse_se(s, n_boot, seed)).transpose()?;
        let rows = quantile_process(
            &x.to_faer(),
            &y.to_faer(),
            &taus,
            self.with_intercept,
            se_type,
            level,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let k = rows.first().map_or(0, |r| r.estimate.len());
        let mat = |f: &dyn Fn(&QuantileInference) -> &Vec<f64>| {
            faer::Mat::from_fn(rows.len(), k, |i, j| f(&rows[i])[j])
        };
        let d = PyDict::new(py);
        d.set_item("taus", numpy::PyArray1::from_vec(py, taus.clone()))?;
        d.set_item("estimate", (&mat(&|r| &r.estimate)).into_numpy(py))?;
        d.set_item("std_error", (&mat(&|r| &r.std_error)).into_numpy(py))?;
        d.set_item("statistic", (&mat(&|r| &r.statistic)).into_numpy(py))?;
        d.set_item("p_value", (&mat(&|r| &r.p_value)).into_numpy(py))?;
        d.set_item("conf_low", (&mat(&|r| &r.conf_low)).into_numpy(py))?;
        d.set_item("conf_high", (&mat(&|r| &r.conf_high)).into_numpy(py))?;
        Ok(d)
    }

    /// Hall–Sheather bandwidth of ``quantreg::bandwidth.rq(tau, n, hs =
    /// TRUE)`` (``alpha = 0.05``), the ``h`` of the ``"nid"`` / ``"iid"``
    /// standard errors (anofox-regression ``hall_sheather_bandwidth``).
    #[staticmethod]
    fn hall_sheather_bandwidth(tau: f64, n: usize) -> PyResult<f64> {
        if !(tau > 0.0 && tau < 1.0) || n == 0 {
            return Err(PyValueError::new_err(format!(
                "hall_sheather_bandwidth needs 0 < tau < 1 and n >= 1, got tau={tau}, n={n}"
            )));
        }
        Ok(anofox_regression::solvers::quantile_inference::hall_sheather_bandwidth(tau, n))
    }

    /// Check if the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get the quantile (tau) that was estimated.
    /// The L1 penalty ``alpha`` given at construction.
    #[getter]
    fn alpha(&self) -> f64 {
        self.alpha
    }

    #[getter]
    fn tau(&self) -> f64 {
        self.tau
    }

    /// Get the model coefficients (excluding intercept).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Get the intercept term.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok(fitted.intercept())
    }

    /// Get the pseudo R-squared (Koenker-Machado).
    #[getter]
    fn pseudo_r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok(fitted.pseudo_r_squared())
    }

    /// Get the check function loss (quantile loss).
    #[getter]
    fn check_loss(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok(fitted.check_loss())
    }

    /// Get residuals.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok((&fitted.result().residuals).into_numpy(py))
    }

    /// Get fitted values.
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok((&fitted.result().fitted_values).into_numpy(py))
    }

    /// Get number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        Ok(fitted.result().n_observations)
    }

    /// Get a formatted summary of the regression results.
    fn summary(&self) -> PyResult<String> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;

        let result = fitted.result();
        let mut summary = String::new();

        summary.push_str(&format!(
            "Quantile Regression Results (tau = {:.2})\n",
            self.tau
        ));
        summary.push_str("==========================================\n\n");

        summary.push_str(&format!(
            "Observations:       {:>10}\n",
            result.n_observations
        ));
        summary.push_str(&format!(
            "Pseudo R-squared:   {:>10.6}\n",
            fitted.pseudo_r_squared()
        ));
        summary.push_str(&format!(
            "Check loss:         {:>10.4}\n",
            fitted.check_loss()
        ));
        summary.push('\n');

        summary.push_str("Coefficients:\n");
        summary.push_str("-------------------------------------------------\n");

        // Intercept
        if let Some(intercept) = result.intercept {
            summary.push_str(&format!("const   {:>12.6}\n", intercept));
        }

        // Coefficients
        for i in 0..result.coefficients.nrows() {
            summary.push_str(&format!(
                "x{}      {:>12.6}\n",
                i + 1,
                result.coefficients[i]
            ));
        }
        summary.push_str("-------------------------------------------------\n");

        Ok(summary)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Whether the IRLS / simplex fit met its stopping rule (anofox-regression
    /// ``IterativeFit::converged``).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;
        Ok(anofox_regression::solvers::IterativeFit::converged(fitted))
    }

    /// Iterations the IRLS / simplex fit used (anofox-regression ``IterativeFit::iterations``).
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Quantile"))?;
        crate::pymodels::model_info::model_info_dict(py, fitted.model_info())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}

/// Parse the `se` keyword of the quantile inference methods.
fn parse_se(se: &str, n_boot: usize, seed: u64) -> PyResult<QuantileSe> {
    crate::expressions::parse_quantile_se(se, Some(n_boot), Some(seed))
        .map_err(PyValueError::new_err)
}

/// A `QuantileInference` as a Python dict.
fn inference_dict<'py>(
    py: Python<'py>,
    inf: &QuantileInference,
    se: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let arr = |v: &Vec<f64>| numpy::PyArray1::from_vec(py, v.clone());
    let d = PyDict::new(py);
    d.set_item("estimate", arr(&inf.estimate))?;
    d.set_item("std_error", arr(&inf.std_error))?;
    d.set_item("statistic", arr(&inf.statistic))?;
    d.set_item("p_value", arr(&inf.p_value))?;
    d.set_item("conf_low", arr(&inf.conf_low))?;
    d.set_item("conf_high", arr(&inf.conf_high))?;
    d.set_item("covariance", (&inf.covariance).into_numpy(py))?;
    d.set_item("df_residual", inf.df_residual)?;
    d.set_item("bandwidth", inf.bandwidth)?;
    d.set_item("sparsity", inf.sparsity)?;
    d.set_item("n_boot", inf.n_boot)?;
    d.set_item("se", se.to_ascii_lowercase())?;
    d.set_item("tau", inf.tau)?;
    d.set_item("level", inf.conf_level)?;
    Ok(d)
}
