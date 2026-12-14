//! PyO3 wrapper for Augmented Linear Model (ALM).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{
    AlmDistribution, AlmLoss, AlmRegressor, FittedAlm, FittedRegressor, LinkFunction, Regressor,
};

use crate::utils::{IntoNumpy, ToFaer};

/// Convert string to AlmDistribution enum.
pub fn parse_distribution(s: &str) -> PyResult<AlmDistribution> {
    match s.to_lowercase().as_str() {
        "normal" | "gaussian" => Ok(AlmDistribution::Normal),
        "laplace" => Ok(AlmDistribution::Laplace),
        "student_t" | "studentt" | "t" => Ok(AlmDistribution::StudentT),
        "logistic" => Ok(AlmDistribution::Logistic),
        "asymmetric_laplace" | "asymmetriclaplace" => Ok(AlmDistribution::AsymmetricLaplace),
        "generalised_normal" | "generalisednormal" | "generalized_normal" => Ok(AlmDistribution::GeneralisedNormal),
        "s" => Ok(AlmDistribution::S),
        "lognormal" | "log_normal" => Ok(AlmDistribution::LogNormal),
        "loglaplace" | "log_laplace" => Ok(AlmDistribution::LogLaplace),
        "logs" | "log_s" => Ok(AlmDistribution::LogS),
        "loggeneralisednormal" | "log_generalised_normal" => Ok(AlmDistribution::LogGeneralisedNormal),
        "gamma" => Ok(AlmDistribution::Gamma),
        "inverse_gaussian" | "inversegaussian" => Ok(AlmDistribution::InverseGaussian),
        "exponential" => Ok(AlmDistribution::Exponential),
        "folded_normal" | "foldednormal" => Ok(AlmDistribution::FoldedNormal),
        "rectified_normal" | "rectifiednormal" => Ok(AlmDistribution::RectifiedNormal),
        "beta" => Ok(AlmDistribution::Beta),
        "logit_normal" | "logitnormal" => Ok(AlmDistribution::LogitNormal),
        "poisson" => Ok(AlmDistribution::Poisson),
        "negative_binomial" | "negativebinomial" | "negbin" => Ok(AlmDistribution::NegativeBinomial),
        "binomial" => Ok(AlmDistribution::Binomial),
        "geometric" => Ok(AlmDistribution::Geometric),
        "cumulative_logistic" | "cumulativelogistic" | "ordinal_logistic" => Ok(AlmDistribution::CumulativeLogistic),
        "cumulative_normal" | "cumulativenormal" | "ordinal_probit" => Ok(AlmDistribution::CumulativeNormal),
        "boxcox_normal" | "boxcoxnormal" | "box_cox" => Ok(AlmDistribution::BoxCoxNormal),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            format!("Unknown distribution: '{}'. Available: normal, laplace, student_t, logistic, asymmetric_laplace, generalised_normal, s, lognormal, loglaplace, logs, loggeneralisednormal, gamma, inverse_gaussian, exponential, folded_normal, rectified_normal, beta, logit_normal, poisson, negative_binomial, binomial, geometric, cumulative_logistic, cumulative_normal, boxcox_normal", s)
        )),
    }
}

/// Convert string to LinkFunction enum.
fn parse_link(s: &str) -> PyResult<LinkFunction> {
    match s.to_lowercase().as_str() {
        "identity" => Ok(LinkFunction::Identity),
        "log" => Ok(LinkFunction::Log),
        "logit" => Ok(LinkFunction::Logit),
        "probit" => Ok(LinkFunction::Probit),
        "inverse" => Ok(LinkFunction::Inverse),
        "sqrt" => Ok(LinkFunction::Sqrt),
        "cloglog" | "complementary_log_log" => Ok(LinkFunction::Cloglog),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            format!("Unknown link function: '{}'. Available: identity, log, logit, probit, inverse, sqrt, cloglog", s)
        )),
    }
}

/// Convert string to AlmLoss enum.
fn parse_loss(s: &str, role_trim: Option<f64>) -> PyResult<AlmLoss> {
    match s.to_lowercase().as_str() {
        "likelihood" | "mle" => Ok(AlmLoss::Likelihood),
        "mse" => Ok(AlmLoss::MSE),
        "mae" => Ok(AlmLoss::MAE),
        "ham" => Ok(AlmLoss::HAM),
        "role" => Ok(AlmLoss::ROLE {
            trim: role_trim.unwrap_or(0.05),
        }),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown loss function: '{}'. Available: likelihood, mse, mae, ham, role",
            s
        ))),
    }
}

/// Augmented Linear Model (ALM).
///
/// A flexible regression model supporting 24+ distributions with configurable link functions.
/// Based on the greybox R package methodology.
///
/// Parameters
/// ----------
/// distribution : str, default "normal"
///     The distribution family. Options include:
///     - Continuous: "normal", "laplace", "student_t", "logistic", "asymmetric_laplace",
///       "generalised_normal", "s"
///     - Positive: "lognormal", "loglaplace", "logs", "loggeneralisednormal", "gamma",
///       "inverse_gaussian", "exponential", "folded_normal", "rectified_normal"
///     - Bounded (0,1): "beta", "logit_normal"
///     - Count: "poisson", "negative_binomial", "binomial", "geometric"
///     - Ordinal: "cumulative_logistic", "cumulative_normal"
///     - Transformed: "boxcox_normal"
/// link : str, optional
///     Link function. If None, uses canonical link for the distribution.
///     Options: "identity", "log", "logit", "probit", "inverse", "sqrt", "cloglog"
/// loss : str, default "likelihood"
///     Loss function for convergence criterion.
///     Options: "likelihood" (MLE), "mse", "mae", "ham" (Half Absolute Moment), "role" (ROLE)
/// role_trim : float, optional
///     Fraction of observations to trim when using ROLE loss (0.0 to 0.5, default 0.05).
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// compute_inference : bool, default True
///     Whether to compute statistical inference.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// max_iter : int, default 100
///     Maximum number of iterations.
/// tol : float, default 1e-8
///     Tolerance for convergence.
/// extra_parameter : float, optional
///     Extra parameter for certain distributions (e.g., degrees of freedom for Student-t).
#[pyclass(name = "ALM")]
pub struct PyALM {
    distribution: String,
    link: Option<String>,
    loss: String,
    role_trim: Option<f64>,
    with_intercept: bool,
    compute_inference: bool,
    confidence_level: f64,
    max_iter: usize,
    tol: f64,
    extra_parameter: Option<f64>,
    fitted: Option<FittedAlm>,
}

#[pymethods]
impl PyALM {
    #[new]
    #[pyo3(signature = (distribution="normal", link=None, loss="likelihood", role_trim=None, add_intercept=None, with_intercept=None, compute_inference=true, confidence_level=0.95, max_iter=100, tol=1e-8, extra_parameter=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        distribution: &str,
        link: Option<&str>,
        loss: &str,
        role_trim: Option<f64>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
        confidence_level: f64,
        max_iter: usize,
        tol: f64,
        extra_parameter: Option<f64>,
    ) -> PyResult<Self> {
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            distribution: distribution.to_string(),
            link: link.map(|s| s.to_string()),
            loss: loss.to_string(),
            role_trim,
            with_intercept,
            compute_inference,
            confidence_level,
            max_iter,
            tol,
            extra_parameter,
            fitted: None,
        })
    }

    /// Create a Normal (Gaussian) ALM.
    #[staticmethod]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true))]
    fn normal(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "normal",
            None,
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            None,
        )
    }

    /// Create a Laplace ALM.
    #[staticmethod]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true))]
    fn laplace(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "laplace",
            None,
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            None,
        )
    }

    /// Create a Student-t ALM.
    #[staticmethod]
    #[pyo3(signature = (df=5.0, add_intercept=None, with_intercept=None, compute_inference=true))]
    fn student_t(
        py: Python<'_>,
        df: f64,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "student_t",
            None,
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            Some(df),
        )
    }

    /// Create a Gamma ALM (for positive continuous data).
    #[staticmethod]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true))]
    fn gamma(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "gamma",
            Some("log"),
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            None,
        )
    }

    /// Create a Beta ALM (for data in (0,1)).
    #[staticmethod]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true))]
    fn beta(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "beta",
            Some("logit"),
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            None,
        )
    }

    /// Create a Poisson ALM (for count data).
    #[staticmethod]
    #[pyo3(signature = (add_intercept=None, with_intercept=None, compute_inference=true))]
    fn poisson(
        py: Python<'_>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        compute_inference: bool,
    ) -> PyResult<Self> {
        Self::new(
            py,
            "poisson",
            Some("log"),
            "likelihood",
            None,
            add_intercept,
            with_intercept,
            compute_inference,
            0.95,
            100,
            1e-8,
            None,
        )
    }

    /// Fit the ALM model.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Training data.
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("ALM", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let dist = parse_distribution(&slf.distribution)?;
        let loss = parse_loss(&slf.loss, slf.role_trim)?;

        let mut builder = AlmRegressor::builder()
            .distribution(dist)
            .loss(loss)
            .with_intercept(slf.with_intercept)
            .compute_inference(slf.compute_inference)
            .confidence_level(slf.confidence_level)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol);

        if let Some(ref link_str) = slf.link {
            let link = parse_link(link_str)?;
            builder = builder.link(link);
        }

        if let Some(extra) = slf.extra_parameter {
            builder = builder.extra_parameter(extra);
        }

        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict target values.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.intercept())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted
            .result()
            .p_values
            .as_ref()
            .map(|pv| pv.into_numpy(py)))
    }

    #[getter]
    fn aic(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.result().aic)
    }

    #[getter]
    fn bic(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.result().bic)
    }

    #[getter]
    fn scale(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.scale())
    }

    #[getter]
    fn distribution(&self) -> &str {
        &self.distribution
    }

    #[getter]
    fn link_function(&self) -> Option<&str> {
        self.link.as_deref()
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok((&fitted.result().residuals).into_numpy(py))
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok((&fitted.result().fitted_values).into_numpy(py))
    }

    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;

        Ok(fitted.result().n_observations)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Loss the fit minimised: ``"likelihood"``, ``"mse"``, ``"mae"``, ``"ham"``
    /// or ``"role"``.
    #[getter]
    fn loss(&self) -> PyResult<String> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(match fitted.loss() {
            AlmLoss::Likelihood => "likelihood".to_string(),
            AlmLoss::MSE => "mse".to_string(),
            AlmLoss::MAE => "mae".to_string(),
            AlmLoss::HAM => "ham".to_string(),
            AlmLoss::ROLE { .. } => "role".to_string(),
            other => format!("{other:?}").to_lowercase(),
        })
    }

    /// Extra distribution parameter of the fit (degrees of freedom, shape,
    /// size, ...; estimated unless set), ``None`` for distributions without one.
    #[getter]
    fn extra_parameter(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.extra_parameter())
    }

    /// Coefficient covariance as R ``vcov(greybox::alm)``, intercept first;
    /// ``None`` without ``compute_inference=True``.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, numpy::PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.vcov().map(|m| m.into_numpy(py)))
    }

    /// Wald statistics ``estimate / SE`` of the slopes (``None`` without
    /// ``compute_inference=True``).
    #[getter]
    fn t_statistics<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, numpy::PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted
            .result()
            .t_statistics
            .as_ref()
            .map(|v| v.into_numpy(py)))
    }

    /// Lower confidence bounds of the slopes at ``confidence_level`` (``None``
    /// without ``compute_inference=True``).
    #[getter]
    fn conf_interval_lower<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, numpy::PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted
            .result()
            .conf_interval_lower
            .as_ref()
            .map(|v| v.into_numpy(py)))
    }

    /// Upper confidence bounds of the slopes at ``confidence_level`` (``None``
    /// without ``compute_inference=True``).
    #[getter]
    fn conf_interval_upper<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, numpy::PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted
            .result()
            .conf_interval_upper
            .as_ref()
            .map(|v| v.into_numpy(py)))
    }

    /// Standard error of the intercept (``None`` without inference or intercept).
    #[getter]
    fn intercept_std_error(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.result().intercept_std_error)
    }

    /// Wald statistic of the intercept.
    #[getter]
    fn intercept_t_statistic(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.result().intercept_t_statistic)
    }

    /// p-value of the intercept.
    #[getter]
    fn intercept_p_value(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.result().intercept_p_value)
    }

    /// Confidence interval of the intercept as ``(lower, upper)``.
    #[getter]
    fn intercept_conf_interval(&self) -> PyResult<Option<(f64, f64)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(fitted.result().intercept_conf_interval)
    }

    /// Whether the optimiser met its stopping rule (anofox-regression
    /// ``IterativeFit::converged``).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
        Ok(anofox_regression::solvers::IterativeFit::converged(fitted))
    }

    /// Iterations the optimiser used (anofox-regression ``IterativeFit::iterations``).
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ALM"))?;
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
