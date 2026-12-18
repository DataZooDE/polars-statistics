//! rms-style effects on a fitted model: inter-quartile-range effects
//! (`summary.rms`), contrasts (`contrast.rms`) and partial-effect curves
//! (`Predict`), backed by `anofox_regression::effects::ModelSpec`.
//!
//! The predictors come from `ps.Terms` as plain kwargs ([`EffectsSpecKwargs`]);
//! the inputs are the response and the raw predictor columns (categorical
//! predictors as level codes `0..L-1`). The design is built by the
//! `ModelSpec` itself (main effects, then interactions), so the fitted
//! coefficients line up with it; spline knots are frozen from the kwargs or
//! placed on the data (`rcspline.eval`), and the `datadist` limits come from
//! the data.

use anofox_regression::effects::{Critical, Limits, ModelSpec, PredictorKind};
use anofox_regression::splines::{rcs_default_knots_with, Lsp, Rcs, RcsNorm};
use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::rms::{fit_xy, ModelFit};

/// The predictors of an effects model, as produced by the Python wrappers.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct EffectsSpecKwargs {
    /// Predictor names (main-effect terms, formula order).
    pub predictor_names: Vec<String>,
    /// `"linear"`, `"rcs"`, `"lsp"` or `"categorical"`.
    pub predictor_kinds: Vec<String>,
    /// Knots of a `rcs` (frozen) or `lsp` predictor.
    pub predictor_knots: Vec<Option<Vec<f64>>>,
    /// Number of knots of a `rcs` predictor without frozen knots.
    pub predictor_n_knots: Vec<Option<usize>>,
    /// `rcs` normalisation (0, 1 or 2; default 2).
    pub predictor_norm: Vec<Option<u8>>,
    /// `rcs` tied-extreme fraction (default 0.05).
    pub predictor_fractied: Vec<Option<f64>>,
    /// Number of levels of a categorical predictor (coded `0..L-1`).
    pub predictor_n_levels: Vec<Option<usize>>,
    /// Labels of a categorical predictor's levels (for the output).
    pub predictor_level_labels: Vec<Option<Vec<String>>>,
    /// Interactions: `[a, b]` predictor positions.
    pub interactions: Vec<Vec<usize>>,
    /// Per interaction: rms `%ia%`.
    pub interaction_restricted: Vec<bool>,
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// Confidence level.
    pub level: f64,
}

/// A fitted effects model: the specification and the fit on its design.
pub struct EffectsFit {
    /// The model specification (predictors, knots, limits, interactions).
    pub spec: ModelSpec,
    /// Intercept-first coefficients and covariance.
    fit: ModelFit,
    /// Critical value distribution (t for OLS, normal otherwise).
    pub critical: Critical,
}

impl EffectsFit {
    /// Intercept-first coefficients.
    pub fn beta(&self) -> &Col<f64> {
        &self.fit.beta
    }
    /// Their covariance.
    pub fn vcov(&self) -> &Mat<f64> {
        &self.fit.vcov
    }
    /// Complete cases used.
    pub fn n_observations(&self) -> usize {
        self.fit.n
    }
}

fn mode_code(codes: &[f64], n_levels: usize) -> f64 {
    let mut counts = vec![0usize; n_levels];
    for &c in codes {
        if c >= 0.0 && (c as usize) < n_levels {
            counts[c as usize] += 1;
        }
    }
    let mut best = 0;
    for (k, &c) in counts.iter().enumerate() {
        if c > counts[best] {
            best = k;
        }
    }
    best as f64
}

/// Build the specification on the complete cases and fit the model.
/// `inputs[0]` = y, `inputs[1..]` = one raw column per predictor.
pub fn effects_fit(
    inputs: &[Series],
    spec: &EffectsSpecKwargs,
    what: &str,
) -> PolarsResult<Option<EffectsFit>> {
    let err = |m: String| polars_err!(ComputeError: "{}: {}", what, m);
    let k = spec.predictor_names.len();
    if k == 0 {
        return Err(err("no predictors given".into()));
    }
    for (name, len) in [
        ("predictor_kinds", spec.predictor_kinds.len()),
        ("predictor_knots", spec.predictor_knots.len()),
        ("predictor_n_knots", spec.predictor_n_knots.len()),
        ("predictor_norm", spec.predictor_norm.len()),
        ("predictor_fractied", spec.predictor_fractied.len()),
        ("predictor_n_levels", spec.predictor_n_levels.len()),
    ] {
        if len != k {
            return Err(err(format!("{name} has {len} entries for {k} predictors")));
        }
    }
    if inputs.len() != k + 1 {
        return Err(err(format!(
            "expected y and {k} predictor columns, got {} inputs",
            inputs.len()
        )));
    }
    if spec.interactions.len() != spec.interaction_restricted.len() {
        return Err(err(
            "interactions and interaction_restricted differ in length".into(),
        ));
    }
    let (data, y) = super::rms::complete_cases(inputs)?;
    let n = data.nrows();
    let cols: Vec<Vec<f64>> = (0..k)
        .map(|j| (0..n).map(|i| data[(i, j)]).collect())
        .collect();
    let mut ms = ModelSpec::new();
    for j in 0..k {
        let name = &spec.predictor_names[j];
        let x = &cols[j];
        match spec.predictor_kinds[j].as_str() {
            "linear" => {
                if n == 0 {
                    return Ok(None);
                }
                ms.linear(name, x);
            }
            "rcs" => {
                if n == 0 {
                    return Ok(None);
                }
                let knots = match &spec.predictor_knots[j] {
                    Some(k) => k.clone(),
                    None => {
                        let nk = spec.predictor_n_knots[j].unwrap_or(5);
                        let fractied = spec.predictor_fractied[j].unwrap_or(0.05);
                        match rcs_default_knots_with(x, nk, fractied) {
                            Ok(k) => k,
                            Err(e) => return Err(err(format!("rcs({name}): {e}"))),
                        }
                    }
                };
                let norm = match spec.predictor_norm[j].unwrap_or(2) {
                    0 => RcsNorm::None,
                    1 => RcsNorm::LastInterval,
                    _ => RcsNorm::Range,
                };
                let rcs = Rcs::new(&knots)
                    .map_err(|e| err(format!("rcs({name}): {e}")))?
                    .with_norm(norm);
                ms.rcs(name, rcs, x);
            }
            "lsp" => {
                if n == 0 {
                    return Ok(None);
                }
                let knots = spec.predictor_knots[j]
                    .as_ref()
                    .ok_or_else(|| err(format!("lsp({name}) needs knots")))?;
                let lsp = Lsp::new(knots).map_err(|e| err(format!("lsp({name}): {e}")))?;
                ms.lsp(name, lsp, x);
            }
            "categorical" => {
                let l = spec.predictor_n_levels[j]
                    .filter(|&l| l >= 2)
                    .ok_or_else(|| err(format!("categorical {name} needs >= 2 levels")))?;
                let levels: Vec<f64> = (0..l).map(|c| c as f64).collect();
                let top = (l - 1) as f64;
                let limits = Limits::new(f64::NAN, mode_code(x, l), f64::NAN, 0.0, top, 0.0, top);
                ms.add_predictor(name, PredictorKind::Categorical(levels), limits, None)
                    .map_err(|e| err(format!("{name}: {e}")))?;
            }
            other => {
                return Err(err(format!(
                    "predictor {name}: kind '{other}' is not supported (linear, rcs, lsp, \
                     categorical)"
                )))
            }
        }
    }
    for (pair, &restricted) in spec.interactions.iter().zip(&spec.interaction_restricted) {
        let [a, b] = pair.as_slice() else {
            return Err(err("an interaction needs two predictor positions".into()));
        };
        if *a >= k || *b >= k || a == b {
            return Err(err(format!("invalid interaction [{a}, {b}]")));
        }
        if restricted {
            ms.restricted_interaction(*a, *b);
        } else {
            ms.interaction(*a, *b);
        }
    }
    let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let design = ms
        .design(&slices)
        .map_err(|e| err(format!("design: {e:?}")))?;
    let x = design.matrix();
    let Some(fit) = fit_xy(&x, &y, &spec.model, what)? else {
        return Ok(None);
    };
    let critical = match fit.df_residual {
        Some(d) => Critical::StudentT(d),
        None => Critical::Normal,
    };
    Ok(Some(EffectsFit {
        spec: ms,
        fit,
        critical,
    }))
}

/// Label of level code `v` of categorical predictor `p` (None for numeric).
fn level_label(spec: &EffectsSpecKwargs, p: usize, v: f64) -> Option<String> {
    if spec.predictor_kinds.get(p).map(String::as_str) != Some("categorical") {
        return None;
    }
    let code = v as usize;
    Some(
        spec.predictor_level_labels
            .get(p)
            .and_then(|l| l.as_ref())
            .and_then(|l| l.get(code).cloned())
            .unwrap_or_else(|| code.to_string()),
    )
}

fn check_level(level: f64, what: &str) -> PolarsResult<()> {
    if !(level > 0.0 && level < 1.0) {
        return Err(polars_err!(ComputeError: "{}: level must be in (0, 1), got {}", what, level));
    }
    Ok(())
}

fn list_f64(name: &str, v: Vec<f64>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

fn list_opt_f64(name: &str, v: Vec<Option<f64>>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

fn list_str(name: &str, v: Vec<String>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

// ============================================================================
// summary.rms
// ============================================================================

/// Output dtype of `pl_rms_summary`.
#[cfg(feature = "python")]
fn rms_summary_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields = vec![Field::new("predictor".into(), list(DataType::String))];
    for f in ["low", "high", "diff"] {
        fields.push(Field::new(f.into(), list(DataType::Float64)));
    }
    fields.push(Field::new("low_level".into(), list(DataType::String)));
    fields.push(Field::new("high_level".into(), list(DataType::String)));
    for f in [
        "effect",
        "se",
        "lower",
        "upper",
        "ratio",
        "ratio_lower",
        "ratio_upper",
    ] {
        fields.push(Field::new(f.into(), list(DataType::Float64)));
    }
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_summary".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_summary`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = one raw column per
/// predictor. One row per numeric predictor (inter-quartile effect, other
/// predictors at their adjust-to values) and per non-reference level of a
/// categorical predictor (against the adjust-to level). `ratio*` are the
/// exponentiated effect and limits for a logistic model (odds ratios), null
/// for OLS. A failed fit gives empty lists.
pub fn rms_summary_fit(inputs: &[Series], spec: &EffectsSpecKwargs) -> PolarsResult<Series> {
    let what = "rms_summary";
    check_level(spec.level, what)?;
    let fit = effects_fit(inputs, spec, what)?;
    let rows = fit.as_ref().map_or_else(Vec::new, |f| {
        f.spec
            .summary(f.beta(), f.vcov(), true, f.critical, spec.level)
    });
    let categorical = |p: usize| spec.predictor_kinds[p] == "categorical";
    let logistic = !spec.model.eq_ignore_ascii_case("ols");
    let num = |p: usize, v: f64| if categorical(p) { None } else { Some(v) };
    let lvl = |p: usize, v: f64| level_label(spec, p, v);
    let ratio = |v: f64| if logistic { Some(v.exp()) } else { None };
    let fields = [
        list_str(
            "predictor",
            rows.iter()
                .map(|r| spec.predictor_names[r.predictor].clone())
                .collect(),
        ),
        list_opt_f64(
            "low",
            rows.iter().map(|r| num(r.predictor, r.low)).collect(),
        ),
        list_opt_f64(
            "high",
            rows.iter().map(|r| num(r.predictor, r.high)).collect(),
        ),
        list_opt_f64(
            "diff",
            rows.iter()
                .map(|r| num(r.predictor, r.high - r.low))
                .collect(),
        ),
        Series::new(
            "low_level".into(),
            [Series::new(
                "item".into(),
                rows.iter()
                    .map(|r| lvl(r.predictor, r.low))
                    .collect::<Vec<_>>(),
            )],
        ),
        Series::new(
            "high_level".into(),
            [Series::new(
                "item".into(),
                rows.iter()
                    .map(|r| lvl(r.predictor, r.high))
                    .collect::<Vec<_>>(),
            )],
        ),
        list_f64("effect", rows.iter().map(|r| r.effect.estimate).collect()),
        list_f64("se", rows.iter().map(|r| r.effect.se).collect()),
        list_f64("lower", rows.iter().map(|r| r.effect.lower).collect()),
        list_f64("upper", rows.iter().map(|r| r.effect.upper).collect()),
        list_opt_f64(
            "ratio",
            rows.iter().map(|r| ratio(r.effect.estimate)).collect(),
        ),
        list_opt_f64(
            "ratio_lower",
            rows.iter().map(|r| ratio(r.effect.lower)).collect(),
        ),
        list_opt_f64(
            "ratio_upper",
            rows.iter().map(|r| ratio(r.effect.upper)).collect(),
        ),
        Series::new(
            "n_observations".into(),
            [fit.as_ref().map(|f| f.n_observations() as u32)],
        ),
    ];
    StructChunked::from_series("rms_summary".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// summary.rms effects. inputs[0] = y, inputs[1..] = predictor columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_summary_output_dtype)]
fn pl_rms_summary(inputs: &[Series], kwargs: EffectsSpecKwargs) -> PolarsResult<Series> {
    rms_summary_fit(inputs, &kwargs)
}

// ============================================================================
// contrast.rms
// ============================================================================

/// Kwargs of `pl_rms_contrast`: the specification plus the settings
/// (`[predictor, value]` pairs; unset predictors at their adjust-to values).
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RmsContrastKwargs {
    /// Specification.
    #[serde(flatten)]
    pub spec: EffectsSpecKwargs,
    /// First setting.
    pub a: Vec<(usize, f64)>,
    /// Second setting.
    pub b: Vec<(usize, f64)>,
    /// Double contrast: `(a - b) - (a2 - b2)` when both are given.
    pub a2: Option<Vec<(usize, f64)>>,
    /// See `a2`.
    pub b2: Option<Vec<(usize, f64)>>,
}

/// Output dtype of `pl_rms_contrast`.
#[cfg(feature = "python")]
fn rms_contrast_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = ["estimate", "se", "lower", "upper", "statistic", "p_value"]
        .iter()
        .map(|f| Field::new((*f).into(), DataType::Float64))
        .collect();
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_contrast".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_contrast`.
///
/// Input contract as [`rms_summary_fit`]. The contrast is the difference of
/// the linear predictor between settings `a` and `b` (or the double
/// difference with `a2` / `b2`); NaN fields when the fit fails.
pub fn rms_contrast_fit(inputs: &[Series], kwargs: &RmsContrastKwargs) -> PolarsResult<Series> {
    let what = "rms_contrast";
    check_level(kwargs.spec.level, what)?;
    let fit = effects_fit(inputs, &kwargs.spec, what)?;
    let est = match &fit {
        Some(f) => {
            let r = match (&kwargs.a2, &kwargs.b2) {
                (Some(a2), Some(b2)) => f.spec.double_contrast(
                    f.beta(),
                    f.vcov(),
                    true,
                    &kwargs.a,
                    &kwargs.b,
                    a2,
                    b2,
                    f.critical,
                    kwargs.spec.level,
                ),
                (None, None) => f.spec.contrast(
                    f.beta(),
                    f.vcov(),
                    true,
                    &kwargs.a,
                    &kwargs.b,
                    f.critical,
                    kwargs.spec.level,
                ),
                _ => {
                    return Err(polars_err!(
                        ComputeError: "{}: a double contrast needs both a2 and b2", what
                    ))
                }
            };
            Some(r.map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?)
        }
        None => None,
    };
    let get = |f: fn(&anofox_regression::effects::ContrastEstimate) -> f64| {
        est.as_ref().map_or(f64::NAN, f)
    };
    let fields = [
        Series::new("estimate".into(), [get(|e| e.estimate)]),
        Series::new("se".into(), [get(|e| e.se)]),
        Series::new("lower".into(), [get(|e| e.lower)]),
        Series::new("upper".into(), [get(|e| e.upper)]),
        Series::new("statistic".into(), [get(|e| e.statistic)]),
        Series::new("p_value".into(), [get(|e| e.p_value)]),
        Series::new(
            "n_observations".into(),
            [fit.as_ref().map(|f| f.n_observations() as u32)],
        ),
    ];
    StructChunked::from_series("rms_contrast".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// contrast.rms. inputs[0] = y, inputs[1..] = predictor columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_contrast_output_dtype)]
fn pl_rms_contrast(inputs: &[Series], kwargs: RmsContrastKwargs) -> PolarsResult<Series> {
    rms_contrast_fit(inputs, &kwargs)
}

// ============================================================================
// Predict
// ============================================================================

/// Kwargs of `pl_rms_predict`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RmsPredictKwargs {
    /// Specification.
    #[serde(flatten)]
    pub spec: EffectsSpecKwargs,
    /// Predictor whose effect is traced.
    pub predictor: usize,
    /// Values to evaluate (default: 200 points over the `datadist`
    /// prediction range, or every level).
    pub values: Option<Vec<f64>>,
    /// Simultaneous confidence band (multivariate t / normal critical value).
    pub simultaneous: bool,
}

/// Output dtype of `pl_rms_predict`.
#[cfg(feature = "python")]
fn rms_predict_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields: Vec<Field> = ["value", "estimate", "se", "lower", "upper"]
        .iter()
        .map(|f| Field::new((*f).into(), list(DataType::Float64)))
        .collect();
    fields.insert(1, Field::new("level".into(), list(DataType::String)));
    fields.push(Field::new("critical".into(), DataType::Float64));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("rms_predict".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.rms_predict`.
///
/// Input contract as [`rms_summary_fit`]. The linear predictor (with its
/// standard error and confidence band) as `predictor` varies, the other
/// predictors at their adjust-to values. `critical` is the band's critical
/// value. A failed fit gives empty lists.
pub fn rms_predict_fit(inputs: &[Series], kwargs: &RmsPredictKwargs) -> PolarsResult<Series> {
    let what = "rms_predict";
    check_level(kwargs.spec.level, what)?;
    if kwargs.predictor >= kwargs.spec.predictor_names.len() {
        return Err(polars_err!(ComputeError: "{}: no predictor {}", what, kwargs.predictor));
    }
    let fit = effects_fit(inputs, &kwargs.spec, what)?;
    let mut out: Option<(Vec<f64>, Vec<_>, f64)> = None;
    if let Some(f) = &fit {
        let lvl = kwargs.spec.level;
        let r = if kwargs.simultaneous {
            f.spec.predict_grid_simultaneous(
                f.beta(),
                f.vcov(),
                true,
                kwargs.predictor,
                kwargs.values.clone(),
                f.critical,
                lvl,
            )
        } else {
            f.spec
                .predict_grid(
                    f.beta(),
                    f.vcov(),
                    true,
                    kwargs.predictor,
                    kwargs.values.clone(),
                    f.critical,
                    lvl,
                )
                .map(|(x, e)| {
                    let q = 0.5 + lvl / 2.0;
                    let crit = match f.critical {
                        Critical::Normal => statrs::distribution::ContinuousCDF::inverse_cdf(
                            &statrs::distribution::Normal::standard(),
                            q,
                        ),
                        Critical::StudentT(df) => {
                            statrs::distribution::StudentsT::new(0.0, 1.0, df)
                                .map_or(f64::NAN, |d| {
                                    statrs::distribution::ContinuousCDF::inverse_cdf(&d, q)
                                })
                        }
                        _ => f64::NAN,
                    };
                    (x, e, crit)
                })
        };
        out = Some(r.map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?);
    }
    let (values, est, crit) = out.unwrap_or_else(|| (vec![], vec![], f64::NAN));
    let levels: Vec<Option<String>> = values
        .iter()
        .map(|&v| level_label(&kwargs.spec, kwargs.predictor, v))
        .collect();
    let fields = [
        list_f64("value", values),
        Series::new("level".into(), [Series::new("item".into(), levels)]),
        list_f64("estimate", est.iter().map(|e| e.estimate).collect()),
        list_f64("se", est.iter().map(|e| e.se).collect()),
        list_f64("lower", est.iter().map(|e| e.lower).collect()),
        list_f64("upper", est.iter().map(|e| e.upper).collect()),
        Series::new("critical".into(), [crit]),
        Series::new(
            "n_observations".into(),
            [fit.as_ref().map(|f| f.n_observations() as u32)],
        ),
    ];
    StructChunked::from_series("rms_predict".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms Predict curve. inputs[0] = y, inputs[1..] = predictor columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_predict_output_dtype)]
fn pl_rms_predict(inputs: &[Series], kwargs: RmsPredictKwargs) -> PolarsResult<Series> {
    rms_predict_fit(inputs, &kwargs)
}
