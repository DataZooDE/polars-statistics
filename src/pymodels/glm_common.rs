//! Shared helpers for the classic GLM PyModels (Logistic / Probit / Cloglog /
//! Poisson / NegativeBinomial / Gamma / Tweedie): offset validation, the
//! `vcov()` / `family` / `prior_weights` accessors and offset-aware
//! prediction.

use anofox_regression::solvers::{
    FittedBinomial, FittedGamma, FittedNegativeBinomial, FittedPoisson, FittedRegressor,
    FittedTweedie,
};

use anofox_regression::core::{GlmFamily, RegressionResult};
use anofox_regression::inference::{
    fit_glm, glm_cluster_vcov, glm_score_test, lr_test, model_lr_test, profile_confint, wald_test,
    ChiSqTest, Dispersion, GlmData, LikelihoodFit, WaldDistribution,
};
use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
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
    /// The error family (with its link; the negative binomial at its `θ̂`).
    fn glm_family(&self) -> &dyn GlmFamily;
    /// The fit's regression result.
    fn glm_result(&self) -> &RegressionResult;
    /// The fit as a [`LikelihoodFit`] (for likelihood-ratio tests).
    fn glm_likelihood(&self) -> &dyn LikelihoodFit;
    /// Dispersion rule of the family: fixed at 1 (binomial, Poisson,
    /// negative binomial) or Pearson-estimated (Gamma, Tweedie).
    fn glm_dispersion(&self) -> Dispersion;
}

macro_rules! impl_classic_glm {
    ($t:ty, $mu:ident, $eta:ident, $disp:expr, |$s:ident| $weights:expr) => {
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
            fn glm_family(&self) -> &dyn GlmFamily {
                self.family()
            }
            fn glm_result(&self) -> &RegressionResult {
                FittedRegressor::result(self)
            }
            fn glm_likelihood(&self) -> &dyn LikelihoodFit {
                self
            }
            fn glm_dispersion(&self) -> Dispersion {
                $disp
            }
        }
    };
}

const FIXED: Dispersion = Dispersion::Fixed(1.0);

impl_classic_glm!(FittedBinomial, predict, predict_linear, FIXED, |f| f
    .prior_weights());
impl_classic_glm!(FittedPoisson, predict, predict_linear, FIXED, |f| f
    .prior_weights());
impl_classic_glm!(
    FittedNegativeBinomial,
    predict,
    predict_linear,
    FIXED,
    |_f| None
);
impl_classic_glm!(
    FittedTweedie,
    predict_mu,
    predict_eta,
    Dispersion::Estimated,
    |f| f.prior_weights()
);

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
    fn glm_family(&self) -> &dyn GlmFamily {
        self.inner().family()
    }
    fn glm_result(&self) -> &RegressionResult {
        FittedRegressor::result(self)
    }
    fn glm_likelihood(&self) -> &dyn LikelihoodFit {
        self
    }
    fn glm_dispersion(&self) -> Dispersion {
        Dispersion::Estimated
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

// ============================================================================
// Inference add-ons: cluster-robust covariance, LR / score tests, profile
// confidence intervals and Wald tests (anofox-regression `inference`).
// ============================================================================

fn value_err<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> PyErr + '_ {
    move |e| PyValueError::new_err(format!("{what}: {e}"))
}

/// Rows of the training data the fit used: all of them, or the complete
/// cases `na_action` kept.
fn used_rows(result: &RegressionResult, n: usize) -> Vec<usize> {
    match &result.na_info {
        Some(info) if info.has_removed() => info.kept_indices.clone(),
        _ => (0..n).collect(),
    }
}

/// Cluster-robust covariance of a classic GLM, as R
/// `sandwich::vcovCL(glm(...), cluster = ..., type = ..., cadjust = ...)`
/// (anofox-regression `glm_cluster_vcov` at the fitted means).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cluster_vcov_numpy<'py, F: ClassicGlm + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    with_intercept: bool,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    clusters: &Bound<'py, PyAny>,
    cluster_type: &str,
    cadjust: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = x.to_faer();
    let y = y.to_faer();
    let n = x.nrows();
    if y.nrows() != n {
        return Err(PyValueError::new_err(format!(
            "cluster_vcov: y has {} entries but x has {n} rows",
            y.nrows()
        )));
    }
    let codes = crate::pymodels::surface::cluster_codes(clusters)?;
    crate::pymodels::surface::check_cluster_rows(&codes, n)?;
    let options = crate::pymodels::surface::cluster_options(cluster_type, cadjust)?;
    let result = fitted.glm_result();
    let rows = used_rows(result, n);
    let mu = &result.fitted_values;
    if rows.len() != mu.nrows() || rows.iter().any(|&i| i >= n) {
        return Err(PyValueError::new_err(
            "cluster_vcov: x / y are not the data the model was fitted to",
        ));
    }
    let xs = Mat::from_fn(rows.len(), x.ncols(), |r, j| x[(rows[r], j)]);
    let ys: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
    let mus: Vec<f64> = (0..mu.nrows()).map(|i| mu[i]).collect();
    let w: Option<Vec<f64>> = fitted.glm_prior_weights().map(|w| {
        if w.nrows() == n {
            rows.iter().map(|&i| w[i]).collect()
        } else {
            (0..w.nrows()).map(|i| w[i]).collect()
        }
    });
    let kept: Vec<Vec<usize>> = codes
        .iter()
        .map(|c| rows.iter().map(|&i| c[i]).collect())
        .collect();
    let refs: Vec<&[usize]> = kept.iter().map(Vec::as_slice).collect();
    let v = glm_cluster_vcov(
        fitted.glm_family(),
        &xs,
        with_intercept,
        &ys,
        &mus,
        w.as_deref(),
        &refs,
        &options,
    )
    .map_err(value_err("cluster_vcov"))?;
    Ok((&v).into_numpy(py))
}

/// `{statistic, df, p_value}` of a χ² test.
pub(crate) fn chisq_dict<'py>(py: Python<'py>, t: &ChiSqTest) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("statistic", t.statistic)?;
    d.set_item("df", t.df)?;
    d.set_item("p_value", t.p_value)?;
    Ok(d)
}

/// Likelihood-ratio test of `reduced ⊂ full` (anofox-regression `lr_test`).
pub(crate) fn lr_test_dict<'py>(
    py: Python<'py>,
    full: &dyn LikelihoodFit,
    reduced: &dyn LikelihoodFit,
) -> PyResult<Bound<'py, PyDict>> {
    if reduced.n_parameters() >= full.n_parameters() {
        return Err(PyValueError::new_err(format!(
            "lr_test: the reduced model has {} parameters, the full model {} — call \
             full.lr_test(reduced) with a reduced model nested in this one",
            reduced.n_parameters(),
            full.n_parameters()
        )));
    }
    chisq_dict(py, &lr_test(reduced, full))
}

/// Model likelihood-ratio χ² against the null model (`model_lr_test`).
pub(crate) fn model_lr_dict<'py>(
    py: Python<'py>,
    fit: &dyn LikelihoodFit,
) -> PyResult<Bound<'py, PyDict>> {
    let t = model_lr_test(fit)
        .ok_or_else(|| PyValueError::new_err("model_lr_test: the null likelihood is unknown"))?;
    chisq_dict(py, &t)
}

/// Training data re-supplied to a likelihood method: complete, with the
/// fit's prior weights.
struct LikData {
    x: Mat<f64>,
    y: Vec<f64>,
    w: Option<Vec<f64>>,
    off: Option<Vec<f64>>,
}

impl LikData {
    fn new<F: ClassicGlm + ?Sized>(
        what: &str,
        fitted: &F,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        offset: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let x = x.to_faer();
        let y = y.to_faer();
        let n = x.nrows();
        if y.nrows() != n {
            return Err(PyValueError::new_err(format!(
                "{what}: y has {} entries but x has {n} rows",
                y.nrows()
            )));
        }
        if x.col_iter().any(|c| c.iter().any(|v| !v.is_finite()))
            || y.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(format!(
                "{what}: x and y must be finite (drop rows with NaN first)"
            )));
        }
        let off = offset_col(what, offset, n)?.map(|o| o.iter().copied().collect());
        let w = match fitted.glm_prior_weights() {
            Some(w) if w.nrows() != n => {
                return Err(PyValueError::new_err(format!(
                    "{what}: the model was fitted with {} prior weights but x has {n} rows",
                    w.nrows()
                )))
            }
            Some(w) => Some(w.iter().copied().collect()),
            None => None,
        };
        Ok(Self {
            x,
            y: y.iter().copied().collect(),
            w,
            off,
        })
    }

    fn data<'a>(&'a self, x: &'a Mat<f64>, with_intercept: bool) -> GlmData<'a> {
        GlmData::new(x, &self.y)
            .with_intercept(with_intercept)
            .weights(self.w.as_deref())
            .offset(self.off.as_deref())
    }
}

/// Profile-likelihood confidence intervals, `(k, 2)` with the intercept
/// first (R `confint(glm)`, anofox-regression `profile_confint`).
pub(crate) fn profile_confint_numpy<'py, F: ClassicGlm + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    with_intercept: bool,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    offset: Option<PyReadonlyArray1<'py, f64>>,
    level: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let d = LikData::new("profile_confint", fitted, x, y, offset)?;
    let ci = profile_confint(
        fitted.glm_family(),
        &d.data(&d.x, with_intercept),
        fitted.glm_dispersion(),
        level,
    )
    .map_err(value_err("profile_confint"))?;
    let m = Mat::from_fn(ci.len(), 2, |i, j| if j == 0 { ci[i].0 } else { ci[i].1 });
    Ok((&m).into_numpy(py))
}

/// Rao score test for adding `x_add` to this (reduced) model:
/// `{statistic, df, p_value, z}` (`anova(test = "Rao")` and
/// `statmod::glm.scoretest`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_test_dict<'py, F: ClassicGlm + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    with_intercept: bool,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    x_add: PyReadonlyArray2<'py, f64>,
    offset: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = LikData::new("score_test", fitted, x, y, offset)?;
    let xa = x_add.to_faer();
    if xa.nrows() != d.x.nrows() || xa.ncols() == 0 {
        return Err(PyValueError::new_err(format!(
            "score_test: x_add must have {} rows and at least one column",
            d.x.nrows()
        )));
    }
    let family = fitted.glm_family();
    let dispersion = fitted.glm_dispersion();
    let red = d.data(&d.x, with_intercept);
    let err = value_err("score_test");
    let (phi_full, phi_red) = match dispersion {
        Dispersion::Estimated => {
            let xf = Mat::from_fn(d.x.nrows(), d.x.ncols() + xa.ncols(), |i, j| {
                if j < d.x.ncols() {
                    d.x[(i, j)]
                } else {
                    xa[(i, j - d.x.ncols())]
                }
            });
            let full = fit_glm(family, &d.data(&xf, with_intercept), dispersion).map_err(&err)?;
            let r = fit_glm(family, &red, dispersion).map_err(&err)?;
            (full.dispersion, r.dispersion)
        }
        _ => (1.0, 1.0),
    };
    let s = glm_score_test(family, &red, &xa, phi_full).map_err(&err)?;
    let z = if phi_red == phi_full {
        s.z.clone()
    } else {
        glm_score_test(family, &red, &xa, phi_red).map_err(&err)?.z
    };
    let out = chisq_dict(py, &s.test)?;
    out.set_item("z", z)?;
    Ok(out)
}

/// Wald test of `H₀: Cβ = r`: `{statistic, df, p_value, f_statistic,
/// df_residual}` (the last two `None` for a χ² test).
pub(crate) fn wald_dict<'py>(
    py: Python<'py>,
    beta: &Col<f64>,
    vcov: &Mat<f64>,
    contrast: PyReadonlyArray2<'py, f64>,
    rhs: Option<PyReadonlyArray1<'py, f64>>,
    df_residual: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = contrast.to_faer();
    let r = rhs.map(|r| r.to_faer());
    let dist = match df_residual {
        Some(d) if d > 0.0 => WaldDistribution::F { df_residual: d },
        Some(d) => {
            return Err(PyValueError::new_err(format!(
                "wald_test: df_residual must be positive, got {d}"
            )))
        }
        None => WaldDistribution::ChiSquare,
    };
    let t = wald_test(beta, vcov, &c, r.as_ref(), dist).map_err(value_err("wald_test"))?;
    let d = PyDict::new(py);
    d.set_item("statistic", t.chi_square)?;
    d.set_item("df", t.df)?;
    d.set_item("p_value", t.p_value)?;
    d.set_item("f_statistic", t.f)?;
    d.set_item("df_residual", t.df_residual)?;
    Ok(d)
}

/// Wald χ² test of `Cβ = r` on a classic GLM's coefficients (intercept
/// first when fitted), with its model covariance or a supplied one (e.g.
/// [`cluster_vcov_numpy`]).
pub(crate) fn glm_wald_dict<'py, F: ClassicGlm + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    contrast: PyReadonlyArray2<'py, f64>,
    rhs: Option<PyReadonlyArray1<'py, f64>>,
    vcov: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = fitted.glm_result();
    let coef = &result.coefficients;
    let lead = usize::from(result.intercept.is_some());
    let beta = Col::from_fn(coef.nrows() + lead, |j| match (lead, j) {
        (1, 0) => result.intercept.unwrap_or(f64::NAN),
        _ => coef[j - lead],
    });
    let v = match vcov {
        Some(v) => v.to_faer(),
        None => fitted.glm_vcov().ok_or_else(|| {
            PyValueError::new_err(
                "wald_test: the model has no covariance; fit with compute_inference=True \
                 or pass vcov=",
            )
        })?,
    };
    wald_dict(py, &beta, &v, contrast, rhs, None)
}

/// Wald test of `H₀: Cβ = r` from any estimate and its covariance
/// (anofox-regression `wald_test`); exposed as `polars_statistics.wald_test`.
#[pyfunction]
#[pyo3(name = "_wald_test", signature = (beta, vcov, contrast, rhs=None, df_residual=None))]
pub(crate) fn wald_test_fn<'py>(
    py: Python<'py>,
    beta: PyReadonlyArray1<'py, f64>,
    vcov: PyReadonlyArray2<'py, f64>,
    contrast: PyReadonlyArray2<'py, f64>,
    rhs: Option<PyReadonlyArray1<'py, f64>>,
    df_residual: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = beta.to_faer();
    let v = vcov.to_faer();
    wald_dict(py, &b, &v, contrast, rhs, df_residual)
}
