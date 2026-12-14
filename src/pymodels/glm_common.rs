//! Shared helpers for the classic GLM PyModels (Logistic / Probit / Cloglog /
//! Poisson / NegativeBinomial / Gamma / Tweedie): offset validation, the
//! `vcov()` / `family` / `prior_weights` accessors and offset-aware
//! prediction.

use anofox_regression::solvers::{
    FittedBinomial, FittedGamma, FittedNegativeBinomial, FittedPoisson, FittedRegressor,
    FittedTweedie,
};

use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::utils::{IntoNumpy, ToFaer};

/// Validate an optional per-row offset (length `n`, finite) and convert it to
/// a faer column. `what` names the calling method in error messages.
pub(crate) fn offset_col(
    what: &str,
    offset: Option<PyReadonlyArray1<'_, f64>>,
    n: usize,
) -> PyResult<Option<Col<f64>>> {
    let Some(o) = offset else {
        return Ok(None);
    };
    let col = o.to_faer();
    if col.nrows() != n {
        return Err(PyValueError::new_err(format!(
            "{what}: offset has {} entries but the data has {n} rows — they must match.",
            col.nrows()
        )));
    }
    if col.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{what}: offset must be finite."
        )));
    }
    Ok(Some(col))
}

/// `vcov()` result as an optional 2-D numpy array.
pub(crate) fn vcov_numpy<'py>(
    py: Python<'py>,
    vcov: Option<Mat<f64>>,
) -> Option<Bound<'py, PyArray2<f64>>> {
    vcov.as_ref().map(|m| m.into_numpy(py))
}

/// Optional prior weights as a numpy array.
pub(crate) fn weights_numpy<'py>(
    py: Python<'py>,
    w: Option<&Col<f64>>,
) -> Option<Bound<'py, PyArray1<f64>>> {
    w.map(|w| w.into_numpy(py))
}

/// `family` description dict: `name`, `link` plus family-specific extras.
pub(crate) fn family_dict<'py>(
    py: Python<'py>,
    name: &str,
    link: &str,
    extras: &[(&str, f64)],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", name)?;
    d.set_item("link", link)?;
    for (k, v) in extras {
        d.set_item(*k, *v)?;
    }
    Ok(d)
}

/// `eta + offset` (the linear predictor with an offset), or `eta` unchanged.
pub(crate) fn add_offset(eta: Col<f64>, offset: Option<&Col<f64>>) -> Col<f64> {
    match offset {
        None => eta,
        Some(o) => Col::from_fn(eta.nrows(), |i| eta[i] + o[i]),
    }
}

/// The accessors the classic GLM fits share, so each PyModel's new methods
/// are one-liners.
pub(crate) trait ClassicGlm {
    /// Mean prediction `g⁻¹(Xβ)`.
    fn mu(&self, x: &Mat<f64>) -> Col<f64>;
    /// Mean prediction `g⁻¹(Xβ + offset)`.
    fn mu_offset(&self, x: &Mat<f64>, offset: &Col<f64>) -> Col<f64>;
    /// Linear predictor `Xβ` (intercept included).
    fn eta(&self, x: &Mat<f64>) -> Col<f64>;
    /// `φ̂ (XᵀWX)⁻¹`, intercept first (R `vcov(glm)`).
    fn glm_vcov(&self) -> Option<Mat<f64>>;
    /// Prior weights the model was fitted with.
    fn glm_prior_weights(&self) -> Option<&Col<f64>>;
    /// Pearson residuals.
    fn glm_pearson(&self) -> Col<f64>;
    /// Deviance residuals.
    fn glm_deviance(&self) -> Col<f64>;
    /// Working residuals `(y − μ) g'(μ)`.
    fn glm_working(&self) -> Col<f64>;
    /// Whether IRLS converged.
    fn glm_converged(&self) -> bool;
}

macro_rules! impl_classic_glm {
    ($t:ty, $mu:ident, $eta:ident, |$s:ident| $weights:expr) => {
        impl ClassicGlm for $t {
            fn mu(&self, x: &Mat<f64>) -> Col<f64> {
                self.$mu(x)
            }
            fn mu_offset(&self, x: &Mat<f64>, offset: &Col<f64>) -> Col<f64> {
                self.predict_with_offset(x, offset)
            }
            fn eta(&self, x: &Mat<f64>) -> Col<f64> {
                self.$eta(x)
            }
            fn glm_vcov(&self) -> Option<Mat<f64>> {
                self.vcov()
            }
            fn glm_prior_weights(&self) -> Option<&Col<f64>> {
                let $s = self;
                $weights
            }
            fn glm_pearson(&self) -> Col<f64> {
                self.pearson_residuals()
            }
            fn glm_deviance(&self) -> Col<f64> {
                self.deviance_residuals()
            }
            fn glm_working(&self) -> Col<f64> {
                self.working_residuals()
            }
            fn glm_converged(&self) -> bool {
                self.converged
            }
        }
    };
}

impl_classic_glm!(FittedBinomial, predict, predict_linear, |f| f
    .prior_weights());
impl_classic_glm!(FittedPoisson, predict, predict_linear, |f| f
    .prior_weights());
impl_classic_glm!(FittedNegativeBinomial, predict, predict_linear, |_f| None);
impl_classic_glm!(FittedTweedie, predict_mu, predict_eta, |f| f
    .prior_weights());

impl ClassicGlm for FittedGamma {
    fn mu(&self, x: &Mat<f64>) -> Col<f64> {
        self.predict_mu(x)
    }
    fn mu_offset(&self, x: &Mat<f64>, offset: &Col<f64>) -> Col<f64> {
        self.predict_with_offset(x, offset)
    }
    fn eta(&self, x: &Mat<f64>) -> Col<f64> {
        self.predict_eta(x)
    }
    fn glm_vcov(&self) -> Option<Mat<f64>> {
        self.vcov()
    }
    fn glm_prior_weights(&self) -> Option<&Col<f64>> {
        self.inner().prior_weights()
    }
    fn glm_pearson(&self) -> Col<f64> {
        self.inner().pearson_residuals()
    }
    fn glm_deviance(&self) -> Col<f64> {
        self.inner().deviance_residuals()
    }
    fn glm_working(&self) -> Col<f64> {
        self.inner().working_residuals()
    }
    fn glm_converged(&self) -> bool {
        self.inner().converged
    }
}

/// Mean prediction with an optional new offset (validated against `x`).
pub(crate) fn predict_mu<F: ClassicGlm + ?Sized>(
    fitted: &F,
    x: &Mat<f64>,
    offset: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Col<f64>> {
    match offset_col("predict", offset, x.nrows())? {
        None => Ok(fitted.mu(x)),
        Some(o) => Ok(fitted.mu_offset(x, &o)),
    }
}

/// Linear predictor with an optional new offset, `Xβ + offset`.
pub(crate) fn predict_eta<F: ClassicGlm + ?Sized>(
    fitted: &F,
    x: &Mat<f64>,
    offset: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Col<f64>> {
    let o = offset_col("predict", offset, x.nrows())?;
    Ok(add_offset(fitted.eta(x), o.as_ref()))
}
