//! Likelihood-based inference for GLMs as expressions (anofox-regression
//! `inference::likelihood`): the likelihood-ratio test of nested GLMs
//! (`anova(fit0, fit1, test = "LRT")`), Rao's score test for added
//! predictors (`anova(..., test = "Rao")`, `statmod::glm.scoretest`) and
//! profile-likelihood confidence intervals (`confint(glm)`, R >= 4.4).
//!
//! Every model is fitted by `fit_glm` (IRLS, deviance criterion 1e-14, as
//! `glm.fit`) on the rows where every input column is non-null and finite.
//! Degenerate input (no complete rows, a failed fit) gives NaN / null fields
//! rather than an error, so one bad group does not abort a `group_by`.
//!
//! Input layout of every expression: `y`, then the prior weights (when
//! `has_weights`), then the offset (when `has_offset`), then the design
//! columns.

use faer::Mat;
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::core::{
    BinomialFamily, BinomialLink, GlmFamily, NegativeBinomialFamily, PoissonFamily, PoissonLink,
    TweedieFamily,
};
use anofox_regression::inference::{
    fit_glm, glm_score_test, lr_test, profile_confint, Dispersion, GlmData,
};

/// The GLM family of a likelihood expression.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct GlmFamilyKwargs {
    /// `"binomial"`, `"poisson"`, `"gamma"`, `"tweedie"`,
    /// `"negative_binomial"` or `"gaussian"`.
    pub family: String,
    /// Link of the binomial (`"logit"`, `"probit"`, `"cloglog"`) or Poisson
    /// (`"log"`, `"identity"`, `"sqrt"`) family; `None` is the canonical one.
    pub link: Option<String>,
    /// Tweedie variance power (`"tweedie"` only).
    pub var_power: f64,
    /// Link power of the Gamma / Tweedie family (0 = log).
    pub link_power: f64,
    /// Negative-binomial `theta` (held fixed).
    pub theta: f64,
    /// Fit with an intercept.
    pub with_intercept: bool,
    /// A prior-weights column follows `y`.
    pub has_weights: bool,
    /// An offset column follows `y` (and the weights).
    pub has_offset: bool,
}

impl Default for GlmFamilyKwargs {
    fn default() -> Self {
        Self {
            family: "binomial".into(),
            link: None,
            var_power: 1.5,
            link_power: 0.0,
            theta: 1.0,
            with_intercept: true,
            has_weights: false,
            has_offset: false,
        }
    }
}

impl GlmFamilyKwargs {
    /// The family object and its dispersion rule (fixed at 1 for binomial,
    /// Poisson and negative binomial; Pearson-estimated otherwise).
    fn family(&self) -> PolarsResult<(Box<dyn GlmFamily>, Dispersion)> {
        let link = self.link.as_deref();
        let fixed = Dispersion::Fixed(1.0);
        Ok(match self.family.to_ascii_lowercase().as_str() {
            "binomial" => {
                let l = match link.unwrap_or("logit") {
                    "logit" => BinomialLink::Logit,
                    "probit" => BinomialLink::Probit,
                    "cloglog" => BinomialLink::Cloglog,
                    other => {
                        return Err(polars_err!(
                            ComputeError: "binomial link must be 'logit', 'probit' or 'cloglog', got '{}'",
                            other
                        ))
                    }
                };
                (Box::new(BinomialFamily::new(l)), fixed)
            }
            "poisson" => {
                let l = match link.unwrap_or("log") {
                    "log" => PoissonLink::Log,
                    "identity" => PoissonLink::Identity,
                    "sqrt" => PoissonLink::Sqrt,
                    other => {
                        return Err(polars_err!(
                            ComputeError: "poisson link must be 'log', 'identity' or 'sqrt', got '{}'",
                            other
                        ))
                    }
                };
                (Box::new(PoissonFamily::new(l)), fixed)
            }
            "negative_binomial" => {
                if !(self.theta.is_finite() && self.theta > 0.0) {
                    return Err(polars_err!(
                        ComputeError: "negative_binomial needs a positive finite theta, got {}",
                        self.theta
                    ));
                }
                (Box::new(NegativeBinomialFamily::new(self.theta)), fixed)
            }
            "gamma" => (
                Box::new(TweedieFamily::new(2.0, self.link_power)),
                Dispersion::Estimated,
            ),
            "tweedie" => (
                Box::new(TweedieFamily::new(self.var_power, self.link_power)),
                Dispersion::Estimated,
            ),
            "gaussian" => (Box::new(TweedieFamily::gaussian()), Dispersion::Estimated),
            other => {
                return Err(polars_err!(
                    ComputeError: "unknown GLM family '{}' (expected 'binomial', 'poisson', 'gamma', 'tweedie', 'negative_binomial' or 'gaussian')",
                    other
                ))
            }
        })
    }

    /// Number of leading non-design inputs (y, weights, offset).
    fn lead(&self) -> usize {
        1 + usize::from(self.has_weights) + usize::from(self.has_offset)
    }
}

/// Complete-case data: `y`, optional weights / offset and the design columns
/// `inputs[lead..]`.
struct CaseData {
    y: Vec<f64>,
    w: Option<Vec<f64>>,
    off: Option<Vec<f64>>,
    x: Mat<f64>,
}

fn complete(inputs: &[Series], k: &GlmFamilyKwargs) -> PolarsResult<CaseData> {
    let cols: Vec<Float64Chunked> = inputs
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<Vec<_>>>()?;
    let n = cols[0].len();
    let rows: Vec<usize> = (0..n)
        .filter(|&i| cols.iter().all(|c| c.get(i).is_some_and(f64::is_finite)))
        .collect();
    let get = |c: usize| -> Vec<f64> {
        rows.iter()
            .map(|&i| cols[c].get(i).unwrap_or(f64::NAN))
            .collect()
    };
    let lead = k.lead();
    let w = k.has_weights.then(|| get(1));
    let off = k.has_offset.then(|| get(1 + usize::from(k.has_weights)));
    let p = cols.len() - lead;
    let x = Mat::from_fn(rows.len(), p, |r, j| {
        cols[lead + j].get(rows[r]).unwrap_or(f64::NAN)
    });
    Ok(CaseData {
        y: get(0),
        w,
        off,
        x,
    })
}

impl CaseData {
    fn data<'a>(&'a self, x: &'a Mat<f64>, with_intercept: bool) -> GlmData<'a> {
        GlmData::new(x, &self.y)
            .with_intercept(with_intercept)
            .weights(self.w.as_deref())
            .offset(self.off.as_deref())
    }

    fn columns(&self, from: usize, to: usize) -> Mat<f64> {
        Mat::from_fn(self.x.nrows(), to - from, |i, j| self.x[(i, from + j)])
    }
}

/// Kwargs of `pl_glm_lr_test` / `pl_glm_score_test`.
#[derive(Deserialize, Clone, Debug)]
pub struct GlmNestedKwargs {
    /// Number of reduced-model design columns (they come first).
    pub n_reduced: usize,
    /// Family, link and layout.
    #[serde(flatten)]
    pub family: GlmFamilyKwargs,
}

fn u32_field(name: &str, v: Option<usize>) -> Series {
    Series::new(name.into(), [v.map(|v| v as u32)])
}

fn f64_field(name: &str, v: Option<f64>) -> Series {
    Series::new(name.into(), [v.unwrap_or(f64::NAN)])
}

fn list_field(name: &str, v: Vec<f64>) -> Series {
    Series::new(name.into(), [Series::new("item".into(), v)])
}

fn check_layout(what: &str, inputs: &[Series], need: usize) -> PolarsResult<()> {
    if inputs.len() < need {
        return Err(polars_err!(
            ComputeError: "{}: expected at least {} input column(s), got {}",
            what,
            need,
            inputs.len()
        ));
    }
    Ok(())
}

// ============================================================================
// Likelihood-ratio test
// ============================================================================

#[cfg(feature = "python")]
fn lr_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "lr_test".into(),
        DataType::Struct(vec![
            Field::new("statistic".into(), DataType::Float64),
            Field::new("df".into(), DataType::UInt32),
            Field::new("p_value".into(), DataType::Float64),
            Field::new("deviance_reduced".into(), DataType::Float64),
            Field::new("deviance_full".into(), DataType::Float64),
            Field::new("dispersion".into(), DataType::Float64),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.lr_test`: likelihood-ratio test of a
/// reduced GLM against a full GLM containing it, as R
/// `anova(glm(reduced), glm(full), test = "LRT")`:
/// `(D_reduced − D_full) / φ_full` on `k_full − k_reduced` d.f. (`φ = 1` for
/// binomial / Poisson / negative binomial, the full model's Pearson estimate
/// otherwise).
///
/// Input contract: `inputs[0]` = y, then weights / offset per the kwargs,
/// then `n_reduced` reduced-model columns, then the full-model columns.
pub fn glm_lr_test_fit(inputs: &[Series], kwargs: &GlmNestedKwargs) -> PolarsResult<Series> {
    let k = &kwargs.family;
    let lead = k.lead();
    check_layout("lr_test", inputs, lead + kwargs.n_reduced + 1)?;
    let (family, dispersion) = k.family()?;
    let d = complete(inputs, k)?;
    let m = kwargs.n_reduced;
    let xr = d.columns(0, m);
    let xf = d.columns(m, d.x.ncols());
    let fits = if d.y.is_empty() {
        None
    } else {
        let r = fit_glm(&*family, &d.data(&xr, k.with_intercept), dispersion);
        let f = fit_glm(&*family, &d.data(&xf, k.with_intercept), dispersion);
        r.ok().zip(f.ok())
    };
    let t = fits.as_ref().map(|(r, f)| lr_test(r, f));
    let fields = [
        f64_field("statistic", t.map(|t| t.statistic)),
        u32_field("df", t.map(|t| t.df)),
        f64_field("p_value", t.map(|t| t.p_value)),
        f64_field("deviance_reduced", fits.as_ref().map(|(r, _)| r.deviance)),
        f64_field("deviance_full", fits.as_ref().map(|(_, f)| f.deviance)),
        f64_field("dispersion", fits.as_ref().map(|(_, f)| f.dispersion)),
        u32_field("n_observations", Some(d.y.len())),
    ];
    StructChunked::from_series("lr_test".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Likelihood-ratio test of nested GLMs.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=lr_test_output_dtype)]
fn pl_glm_lr_test(inputs: &[Series], kwargs: GlmNestedKwargs) -> PolarsResult<Series> {
    glm_lr_test_fit(inputs, &kwargs)
}

// ============================================================================
// Rao score test
// ============================================================================

#[cfg(feature = "python")]
fn score_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "glm_score_test".into(),
        DataType::Struct(vec![
            Field::new("statistic".into(), DataType::Float64),
            Field::new("df".into(), DataType::UInt32),
            Field::new("p_value".into(), DataType::Float64),
            Field::new("z".into(), DataType::List(Box::new(DataType::Float64))),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.glm_score_test`: Rao's score test for
/// adding the `added` columns to the reduced GLM, evaluated at the reduced
/// fit. `statistic` / `p_value` follow R `anova(fit0, fit1, test = "Rao")`
/// (the χ² scaled by the full model's dispersion); `z` holds the per-column
/// statistics of `statmod::glm.scoretest` (scaled by the reduced model's
/// dispersion). The two coincide for binomial / Poisson / negative binomial.
///
/// Input contract: `inputs[0]` = y, then weights / offset per the kwargs,
/// then `n_reduced` reduced-model columns, then the added columns.
pub fn glm_score_test_fit(inputs: &[Series], kwargs: &GlmNestedKwargs) -> PolarsResult<Series> {
    let k = &kwargs.family;
    let lead = k.lead();
    check_layout("glm_score_test", inputs, lead + kwargs.n_reduced + 1)?;
    let (family, dispersion) = k.family()?;
    let d = complete(inputs, k)?;
    let m = kwargs.n_reduced;
    let xr = d.columns(0, m);
    let xa = d.columns(m, d.x.ncols());
    let run = || -> Option<(f64, usize, f64, Vec<f64>)> {
        if d.y.is_empty() {
            return None;
        }
        let red = d.data(&xr, k.with_intercept);
        let (phi_full, phi_red) = match dispersion {
            Dispersion::Estimated => {
                let xf = d.columns(0, d.x.ncols());
                let full = fit_glm(&*family, &d.data(&xf, k.with_intercept), dispersion).ok()?;
                let r = fit_glm(&*family, &red, dispersion).ok()?;
                (full.dispersion, r.dispersion)
            }
            _ => (1.0, 1.0),
        };
        let s = glm_score_test(&*family, &red, &xa, phi_full).ok()?;
        let z = if phi_red == phi_full {
            s.z.clone()
        } else {
            glm_score_test(&*family, &red, &xa, phi_red).ok()?.z
        };
        Some((s.test.statistic, s.test.df, s.test.p_value, z))
    };
    let r = run();
    let fields = [
        f64_field("statistic", r.as_ref().map(|r| r.0)),
        u32_field("df", r.as_ref().map(|r| r.1)),
        f64_field("p_value", r.as_ref().map(|r| r.2)),
        list_field("z", r.map(|r| r.3).unwrap_or_default()),
        u32_field("n_observations", Some(d.y.len())),
    ];
    StructChunked::from_series("glm_score_test".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Rao score test for adding predictors to a GLM.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=score_test_output_dtype)]
fn pl_glm_score_test(inputs: &[Series], kwargs: GlmNestedKwargs) -> PolarsResult<Series> {
    glm_score_test_fit(inputs, &kwargs)
}

// ============================================================================
// Profile-likelihood confidence intervals
// ============================================================================

/// Kwargs of `pl_glm_profile_confint`.
#[derive(Deserialize, Clone, Debug)]
pub struct GlmProfileKwargs {
    /// Confidence level in (0, 1).
    #[serde(default = "default_level")]
    pub level: f64,
    /// Family, link and layout.
    #[serde(flatten)]
    pub family: GlmFamilyKwargs,
}

/// Estimates and `(lower, upper)` bounds of a profile fit.
type ProfileOut = (Vec<f64>, Vec<(f64, f64)>);

fn default_level() -> f64 {
    0.95
}

#[cfg(feature = "python")]
fn profile_confint_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = || DataType::List(Box::new(DataType::Float64));
    Ok(Field::new(
        "profile_confint".into(),
        DataType::Struct(vec![
            Field::new("estimate".into(), list()),
            Field::new("lower".into(), list()),
            Field::new("upper".into(), list()),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.profile_confint`: profile-likelihood
/// confidence intervals of every coefficient (intercept first), as R
/// `confint(glm(...), level = level)` (R >= 4.4; `MASS::confint.glm`
/// before). A bound the profiling grid does not reach is NaN (R's `NA`).
///
/// Input contract: `inputs[0]` = y, then weights / offset per the kwargs,
/// then the design columns.
pub fn glm_profile_confint_fit(
    inputs: &[Series],
    kwargs: &GlmProfileKwargs,
) -> PolarsResult<Series> {
    let k = &kwargs.family;
    check_layout("profile_confint", inputs, k.lead() + 1)?;
    if !(kwargs.level > 0.0 && kwargs.level < 1.0) {
        return Err(polars_err!(
            ComputeError: "profile_confint: level must be in (0, 1), got {}",
            kwargs.level
        ));
    }
    let (family, dispersion) = k.family()?;
    let d = complete(inputs, k)?;
    let run = || -> Option<ProfileOut> {
        if d.y.is_empty() {
            return None;
        }
        let data = d.data(&d.x, k.with_intercept);
        let fit = fit_glm(&*family, &data, dispersion).ok()?;
        let ci = profile_confint(&*family, &data, dispersion, kwargs.level).ok()?;
        Some((fit.coefficients, ci))
    };
    let (est, ci) = run().unwrap_or_default();
    let fields = [
        list_field("estimate", est),
        list_field("lower", ci.iter().map(|c| c.0).collect()),
        list_field("upper", ci.iter().map(|c| c.1).collect()),
        u32_field("n_observations", Some(d.y.len())),
    ];
    StructChunked::from_series("profile_confint".into(), 1, fields.iter())
        .map(|ca| ca.into_series())
}

/// Profile-likelihood confidence intervals of a GLM.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=profile_confint_output_dtype)]
fn pl_glm_profile_confint(inputs: &[Series], kwargs: GlmProfileKwargs) -> PolarsResult<Series> {
    glm_profile_confint_fit(inputs, &kwargs)
}
