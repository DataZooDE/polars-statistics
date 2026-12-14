//! PyO3 wrapper for Dynamic Linear Model (lmDynamic).

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{
    FittedLmDynamic, FittedRegressor, InformationCriterion, LmDynamicRegressor, Regressor,
};

use crate::pymodels::py_alm::parse_distribution;
use crate::utils::{IntoNumpy, ToFaer};

/// Convert string to InformationCriterion enum.
fn parse_ic(s: &str) -> PyResult<InformationCriterion> {
    match s.to_lowercase().as_str() {
        "aic" => Ok(InformationCriterion::AIC),
        "aicc" | "aic_c" => Ok(InformationCriterion::AICc),
        "bic" => Ok(InformationCriterion::BIC),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown information criterion: '{}'. Available: aic, aicc, bic",
            s
        ))),
    }
}

/// Dynamic Linear Model (lmDynamic).
///
/// A time-varying parameter model that combines multiple candidate regression
/// models using pointwise information criteria weighting. Based on the
/// lmDynamic function from the greybox R package.
///
/// Parameters
/// ----------
/// ic : str, default "aicc"
///     Information criterion for model weighting.
///     Options: "aic", "aicc", "bic"
/// distribution : str, default "normal"
///     The distribution family for residuals.
///     Options: same as ALM distributions.
/// lowess_span : float, optional
///     LOWESS smoothing span (0.05 to 1.0). Use None to disable smoothing.
///     Default is 0.3.
/// max_models : int, optional
///     Maximum number of candidate models (default 4096, upstream's default).
///     Every subset of the predictors is a candidate (2^p models), so the
///     default covers p <= 12; larger p raises an error.
/// with_intercept : bool, default True
///     Whether to include an intercept term.
/// confidence_level : float, default 0.95
///     Confidence level for confidence intervals.
/// auto_span : bool, default False
///     Choose the LOWESS span by minimising greybox's criterion
///     ``Σₘ mean_t(w̃ₜₘ) · mean_t(pICₜₘ)`` over ``[2/n, 1]`` (greybox
///     ``lmDynamic(f = NULL)``; anofox-regression
///     ``LmDynamicRegressorBuilder::auto_span``). Overrides ``lowess_span``;
///     the chosen span is :attr:`span`.
#[pyclass(name = "LmDynamic")]
pub struct PyLmDynamic {
    ic: String,
    distribution: String,
    lowess_span: Option<f64>,
    max_models: Option<usize>,
    with_intercept: bool,
    confidence_level: f64,
    auto_span: bool,
    fitted: Option<FittedLmDynamic>,
}

#[pymethods]
impl PyLmDynamic {
    #[new]
    // `Some(..)` defaults render as `...` in the auto-generated text
    // signature, so spell the real defaults out explicitly (None stays valid).
    #[pyo3(
        signature = (ic="aicc", distribution="normal", lowess_span=Some(0.3), max_models=Some(4096), add_intercept=None, with_intercept=None, confidence_level=0.95, auto_span=false),
        text_signature = "(ic=\"aicc\", distribution=\"normal\", lowess_span=0.3, max_models=4096, add_intercept=None, with_intercept=None, confidence_level=0.95, auto_span=False)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        ic: &str,
        distribution: &str,
        lowess_span: Option<f64>,
        max_models: Option<usize>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        confidence_level: f64,
        auto_span: bool,
    ) -> PyResult<Self> {
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            ic: ic.to_string(),
            distribution: distribution.to_string(),
            lowess_span,
            max_models,
            with_intercept,
            confidence_level,
            auto_span,
            fitted: None,
        })
    }

    /// Fit the dynamic linear model.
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
        crate::pymodels::errors::validate_xy("LmDynamic", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let ic_type = parse_ic(&slf.ic)?;
        let dist = parse_distribution(&slf.distribution)?;

        let mut builder = LmDynamicRegressor::builder()
            .ic(ic_type)
            .distribution(dist)
            .with_intercept(slf.with_intercept)
            .confidence_level(slf.confidence_level);

        if slf.auto_span {
            builder = builder.auto_span();
        } else if let Some(span) = slf.lowess_span {
            builder = builder.lowess_span(span);
        } else {
            builder = builder.no_smoothing();
        }

        if let Some(max) = slf.max_models {
            builder = builder.max_models(max);
        }

        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict target values using time-averaged coefficients.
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get time-averaged coefficients (excludes intercept).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok((&fitted.result().coefficients).into_numpy(py))
    }

    /// Get time-averaged intercept.
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().intercept)
    }

    /// Get time-varying coefficients matrix (n_obs x n_coefs).
    ///
    /// If with_intercept, column 0 is the intercept.
    #[getter]
    fn dynamic_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        let dyn_coef = fitted.dynamic_coefficients();
        let n = dyn_coef.nrows();
        let p = dyn_coef.ncols();

        // Convert faer Mat to numpy 2D array
        let arr = PyArray2::from_vec2(
            py,
            &(0..n)
                .map(|i| (0..p).map(|j| dyn_coef[(i, j)]).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

        Ok(arr)
    }

    /// Get model weights matrix (n_obs x n_models).
    #[getter]
    fn model_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        let weights = fitted.model_weights();
        let n = weights.nrows();
        let m = weights.ncols();

        let arr = PyArray2::from_vec2(
            py,
            &(0..n)
                .map(|i| (0..m).map(|j| weights[(i, j)]).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

        Ok(arr)
    }

    /// Get smoothed model weights matrix (n_obs x n_models) if LOWESS was applied.
    #[getter]
    fn smoothed_weights<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        match fitted.smoothed_weights() {
            Some(weights) => {
                let n = weights.nrows();
                let m = weights.ncols();

                let arr = PyArray2::from_vec2(
                    py,
                    &(0..n)
                        .map(|i| (0..m).map(|j| weights[(i, j)]).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                )
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

                Ok(Some(arr))
            }
            None => Ok(None),
        }
    }

    /// Get pointwise IC values matrix (n_obs x n_models).
    #[getter]
    fn pointwise_ic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        let ic = fitted.pointwise_ic();
        let n = ic.nrows();
        let m = ic.ncols();

        let arr = PyArray2::from_vec2(
            py,
            &(0..n)
                .map(|i| (0..m).map(|j| ic[(i, j)]).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

        Ok(arr)
    }

    /// Get coefficient at a specific time point.
    ///
    /// Parameters
    /// ----------
    /// obs_index : int
    ///     Observation index (0 to n-1).
    /// coef_index : int
    ///     Coefficient index (0 = intercept if with_intercept).
    ///
    /// Returns
    /// -------
    /// float or None
    ///     The coefficient value, or None if indices are out of bounds.
    fn coefficient_at(&self, obs_index: usize, coef_index: usize) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.coefficient_at(obs_index, coef_index))
    }

    /// Get all coefficients at a specific time point.
    ///
    /// Parameters
    /// ----------
    /// obs_index : int
    ///     Observation index (0 to n-1).
    ///
    /// Returns
    /// -------
    /// array or None
    ///     The coefficient values, or None if index is out of bounds.
    fn coefficients_at<'py>(
        &self,
        py: Python<'py>,
        obs_index: usize,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        match fitted.coefficients_at(obs_index) {
            Some(coefs) => Ok(Some(coefs.into_numpy(py))),
            None => Ok(None),
        }
    }

    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().r_squared)
    }

    #[getter]
    fn adj_r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().adj_r_squared)
    }

    #[getter]
    fn mse(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().mse)
    }

    #[getter]
    fn rmse(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().rmse)
    }

    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok(fitted.result().n_observations)
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok((&fitted.result().fitted_values).into_numpy(py))
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;

        Ok((&fitted.result().residuals).into_numpy(py))
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Distribution of the fit, e.g. ``"normal"``.
    #[getter]
    fn distribution(&self) -> PyResult<String> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        Ok(crate::pymodels::py_lm_dynamic::snake_case(&format!(
            "{:?}",
            fitted.distribution()
        )))
    }

    /// Candidate models, in the column order of :meth:`model_weights`: one
    /// ``(included_vars, n_params)`` tuple per model (0-based predictor
    /// indices; ``n_params`` counts the intercept).
    #[getter]
    fn model_specs(&self) -> PyResult<Vec<(Vec<usize>, usize)>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        Ok(fitted
            .model_specs()
            .iter()
            .map(|m| (m.included_vars.clone(), m.n_params))
            .collect())
    }

    /// LOWESS span used to smooth the weights (the chosen one with
    /// ``auto_span=True``), ``None`` without smoothing.
    #[getter]
    fn span(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        Ok(fitted.span())
    }

    /// greybox's span criterion ``Σₘ mean_t(w̃ₜₘ) · mean_t(pICₜₘ)`` with the
    /// weights smoothed at span ``f`` (``auto_span`` minimises it).
    fn span_criterion(&self, f: f64) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        Ok(fitted.span_criterion(f))
    }

    /// Predictions with intervals from the time-averaged model
    /// (anofox-regression ``FittedLmDynamic::predict_with_interval``).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    /// level : float, default 0.95
    /// interval : {"confidence", "prediction"}, default "prediction"
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``fit``, ``se``, ``lower``, ``upper`` (arrays).
    #[pyo3(signature = (x, level=0.95, interval="prediction"))]
    fn predict_interval<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        level: f64,
        interval: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use pyo3::types::PyDictMethods;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
        if !(level > 0.0 && level < 1.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "level must be in (0, 1), got {level}"
            )));
        }
        let kind = match interval.to_ascii_lowercase().as_str() {
            "confidence" => anofox_regression::IntervalType::Confidence,
            "prediction" => anofox_regression::IntervalType::Prediction,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown interval '{other}' (expected 'confidence' or 'prediction')"
                )))
            }
        };
        let r = fitted.predict_with_interval(&x.to_faer(), Some(kind), level);
        let d = pyo3::types::PyDict::new(py);
        d.set_item("fit", (&r.fit).into_numpy(py))?;
        d.set_item("se", (&r.se).into_numpy(py))?;
        d.set_item("lower", (&r.lower).into_numpy(py))?;
        d.set_item("upper", (&r.upper).into_numpy(py))?;
        Ok(d)
    }

    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("LmDynamic"))?;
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

/// `AsymmetricLaplace` -> `asymmetric_laplace`.
pub(crate) fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}
