//! PyO3 wrapper for causal mediation analysis (`Mediation`, the linear case
//! of R's `mediation::mediate`).

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::solvers::mediation::{
    mediate, BootCi, MediationEffect, MediationMethod, MediationOptions, MediationResult,
};

use crate::expressions::mediation_options;

/// Causal mediation analysis for linear models, as R's
/// ``mediation::mediate`` with ``lm`` mediator and outcome models.
///
/// Two OLS models are fitted on the same complete rows: the mediator model
/// ``M ~ X + C`` (``a`` = coefficient of ``X``) and the outcome model
/// ``Y ~ X + M + C`` (``b`` = coefficient of ``M``, ``c_prime`` = coefficient
/// of ``X``). With ``delta = treat_value - control_value``: ACME (indirect
/// effect) ``a * b * delta``, ADE (direct effect) ``c_prime * delta``, total
/// effect ``(a * b + c_prime) * delta`` and the proportion mediated
/// ``ACME / total``.
///
/// Parameters
/// ----------
/// method : {"bootstrap", "sobel", "quasi_bayesian"}, default "bootstrap"
///     Nonparametric case bootstrap (``mediate(boot=TRUE)``), delta-method
///     (Sobel) normal / t inference, or ``mediate``'s default quasi-Bayesian
///     Monte Carlo.
/// boot_ci : {"percentile", "bca"}, default "percentile"
///     Bootstrap interval type (``boot.ci.type``).
/// n_sims : int, default 1000
///     Resamples / Monte Carlo draws.
/// seed : int, default 42
///     Seed of the resampling / Monte Carlo generator.
/// confidence_level : float, default 0.95
/// treat_value : float, default 1.0
///     Treatment value of the contrast (``treat.value``).
/// control_value : float, default 0.0
///     Control value of the contrast (``control.value``).
///
/// Notes
/// -----
/// Point estimates match ``mediation::mediate`` exactly; bootstrap and Monte
/// Carlo intervals use this crate's seeded generator and agree with R within
/// simulation error (validated on the ``anofox-regression`` 0.12.2 fixtures,
/// including ``mediate``'s interval and p-value rules applied to R's own
/// draws).
///
/// Examples
/// --------
/// >>> from polars_statistics import Mediation
/// >>> med = Mediation(method="sobel").fit(y, m, x)
/// >>> med.acme, med.effects()["acme"]["p_value"]
#[pyclass(name = "Mediation")]
pub struct PyMediation {
    options: MediationOptions,
    result: Option<MediationResult>,
}

impl PyMediation {
    fn res(&self) -> PyResult<&MediationResult> {
        self.result
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Mediation"))
    }
}

fn effect_dict<'py>(py: Python<'py>, e: &MediationEffect) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("estimate", e.estimate)?;
    d.set_item("std_error", e.std_error)?;
    d.set_item("statistic", e.statistic)?;
    d.set_item("p_value", e.p_value)?;
    d.set_item("ci_lower", e.conf_low)?;
    d.set_item("ci_upper", e.conf_high)?;
    Ok(d)
}

#[pymethods]
impl PyMediation {
    #[new]
    #[pyo3(signature = (
        method="bootstrap",
        boot_ci="percentile",
        n_sims=1000,
        seed=42,
        confidence_level=0.95,
        treat_value=1.0,
        control_value=0.0
    ))]
    fn new(
        method: &str,
        boot_ci: &str,
        n_sims: usize,
        seed: u64,
        confidence_level: f64,
        treat_value: f64,
        control_value: f64,
    ) -> PyResult<Self> {
        let options = mediation_options(
            method,
            boot_ci,
            n_sims,
            seed,
            confidence_level,
            treat_value,
            control_value,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            options,
            result: None,
        })
    }

    /// Fit the mediator and outcome models and estimate the effects.
    ///
    /// Parameters
    /// ----------
    /// y : array-like of shape (n,)
    ///     Outcome.
    /// m : array-like of shape (n,)
    ///     Mediator.
    /// x : array-like of shape (n,)
    ///     Treatment (binary or continuous).
    /// covariates : array-like of shape (n, k), optional
    ///     Pre-treatment covariates in both models.
    ///
    /// Returns
    /// -------
    /// Mediation
    #[pyo3(signature = (y, m, x, covariates=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        y: PyReadonlyArray1<'py, f64>,
        m: PyReadonlyArray1<'py, f64>,
        x: PyReadonlyArray1<'py, f64>,
        covariates: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let covs: Vec<Vec<f64>> = match covariates {
            None => Vec::new(),
            Some(c) => {
                let a = c.as_array();
                (0..a.ncols()).map(|j| a.column(j).to_vec()).collect()
            }
        };
        let r = mediate(
            &y.as_array().to_vec(),
            &m.as_array().to_vec(),
            &x.as_array().to_vec(),
            &covs,
            &slf.options,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        slf.result = Some(r);
        Ok(slf)
    }

    fn is_fitted(&self) -> bool {
        self.result.is_some()
    }

    /// Average causal mediation effect (indirect effect) estimate.
    #[getter]
    fn acme(&self) -> PyResult<f64> {
        Ok(self.res()?.acme.estimate)
    }

    /// Average direct effect estimate.
    #[getter]
    fn ade(&self) -> PyResult<f64> {
        Ok(self.res()?.ade.estimate)
    }

    /// Total effect estimate.
    #[getter]
    fn total(&self) -> PyResult<f64> {
        Ok(self.res()?.total.estimate)
    }

    /// Proportion mediated ``ACME / total``.
    #[getter]
    fn prop_mediated(&self) -> PyResult<f64> {
        Ok(self.res()?.prop_mediated.estimate)
    }

    /// Coefficient of the treatment in the mediator model.
    #[getter]
    fn a(&self) -> PyResult<f64> {
        Ok(self.res()?.a)
    }

    /// Coefficient of the mediator in the outcome model.
    #[getter]
    fn b(&self) -> PyResult<f64> {
        Ok(self.res()?.b)
    }

    /// Coefficient of the treatment in the outcome model (direct path).
    #[getter]
    fn c_prime(&self) -> PyResult<f64> {
        Ok(self.res()?.c_prime)
    }

    /// R² of the mediator model.
    #[getter]
    fn r_squared_mediator(&self) -> PyResult<f64> {
        Ok(self.res()?.r_squared_mediator)
    }

    /// R² of the outcome model.
    #[getter]
    fn r_squared_outcome(&self) -> PyResult<f64> {
        Ok(self.res()?.r_squared_outcome)
    }

    /// Complete rows used by both models.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        Ok(self.res()?.n_obs)
    }

    /// Resamples or draws that entered the summaries (0 for Sobel).
    #[getter]
    fn n_sims(&self) -> PyResult<usize> {
        Ok(self.res()?.n_sims)
    }

    /// The inference method.
    #[getter]
    fn method(&self) -> String {
        match self.options.method {
            MediationMethod::Sobel => "sobel",
            MediationMethod::QuasiBayesian => "quasi_bayesian",
            _ => "bootstrap",
        }
        .to_string()
    }

    /// The bootstrap interval type.
    #[getter]
    fn boot_ci(&self) -> String {
        match self.options.boot_ci {
            BootCi::Bca => "bca",
            _ => "percentile",
        }
        .to_string()
    }

    /// Inference of every effect.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``{"acme" | "ade" | "total" | "prop_mediated": {"estimate",
    ///     "std_error", "statistic" (Sobel only, else NaN), "p_value",
    ///     "ci_lower", "ci_upper"}}``.
    fn effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.res()?;
        let d = PyDict::new(py);
        d.set_item("acme", effect_dict(py, &r.acme)?)?;
        d.set_item("ade", effect_dict(py, &r.ade)?)?;
        d.set_item("total", effect_dict(py, &r.total)?)?;
        d.set_item("prop_mediated", effect_dict(py, &r.prop_mediated)?)?;
        Ok(d)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }

    /// Readable multi-line summary of the results.
    fn summary(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::generic_summary(slf.as_any())
    }
}
