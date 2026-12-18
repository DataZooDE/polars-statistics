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
    /// Linear predictors of the fit (intercept included), one per complete case.
    pub linear_predictors: Vec<f64>,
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

/// Check the lengths of a specification; returns the number of predictors.
fn check_spec(spec: &EffectsSpecKwargs, what: &str) -> PolarsResult<usize> {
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
    if spec.interactions.len() != spec.interaction_restricted.len() {
        return Err(err(
            "interactions and interaction_restricted differ in length".into(),
        ));
    }
    Ok(k)
}

/// Build the `ModelSpec` on one complete-case column per predictor (knots
/// and `datadist` limits from the data). `None` when there are no rows.
pub fn build_model_spec(
    cols: &[Vec<f64>],
    spec: &EffectsSpecKwargs,
    what: &str,
) -> PolarsResult<Option<ModelSpec>> {
    let err = |m: String| polars_err!(ComputeError: "{}: {}", what, m);
    let k = check_spec(spec, what)?;
    if cols.len() != k {
        return Err(err(format!(
            "expected {k} predictor columns, got {}",
            cols.len()
        )));
    }
    let n = cols.first().map_or(0, Vec::len);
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
    Ok(Some(ms))
}

/// Build the specification on the complete cases and fit the model.
/// `inputs[0]` = y, `inputs[1..]` = one raw column per predictor.
pub fn effects_fit(
    inputs: &[Series],
    spec: &EffectsSpecKwargs,
    what: &str,
) -> PolarsResult<Option<EffectsFit>> {
    let err = |m: String| polars_err!(ComputeError: "{}: {}", what, m);
    let k = check_spec(spec, what)?;
    if inputs.len() != k + 1 {
        return Err(err(format!(
            "expected y and {k} predictor columns, got {} inputs",
            inputs.len()
        )));
    }
    let (data, y) = super::rms::complete_cases(inputs)?;
    let n = data.nrows();
    let cols: Vec<Vec<f64>> = (0..k)
        .map(|j| (0..n).map(|i| data[(i, j)]).collect())
        .collect();
    let Some(ms) = build_model_spec(&cols, spec, what)? else {
        return Ok(None);
    };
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
    let linear_predictors = linear_predictors(&x, &fit.beta);
    Ok(Some(EffectsFit {
        spec: ms,
        fit,
        critical,
        linear_predictors,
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

/// `b0 + x b` for an intercept-first coefficient vector.
pub fn linear_predictors(x: &Mat<f64>, beta: &Col<f64>) -> Vec<f64> {
    (0..x.nrows())
        .map(|i| beta[0] + (0..x.ncols()).map(|j| x[(i, j)] * beta[j + 1]).sum::<f64>())
        .collect()
}

// ============================================================================
// nomogram
// ============================================================================

/// Options of a nomogram.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct NomogramOptions {
    /// Tick values per predictor (level codes for categorical ones); `None`
    /// for rms's defaults.
    pub values: Vec<Option<Vec<f64>>>,
    /// Points of the widest axis.
    pub maxscale: f64,
    /// Approximate number of intervals of the default axes.
    pub nint: usize,
    /// Function axis: `"plogis"` (probability), `"exp"` (e.g. odds or
    /// hazard ratio scale) or none.
    pub fun: Option<String>,
}

impl Default for NomogramOptions {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            maxscale: 100.0,
            nint: 10,
            fun: None,
        }
    }
}

/// A nomogram in long form: one entry per tick of every predictor axis.
#[derive(Debug, Clone, Default)]
pub struct NomogramTable {
    /// Predictor of each tick.
    pub axis: Vec<String>,
    /// Tick value (level code for categorical predictors).
    pub value: Vec<f64>,
    /// Level label of a categorical tick.
    pub level: Vec<Option<String>>,
    /// The predictor's term of the linear predictor at the tick.
    pub xbeta: Vec<f64>,
    /// Points of the tick.
    pub points: Vec<f64>,
    /// Points per unit of the linear predictor.
    pub scale: f64,
    /// Linear predictor at zero total points.
    pub intercept: f64,
    /// Ticks of the total-points axis.
    pub total_points: Vec<f64>,
    /// Linear-predictor values of the `lp` axis.
    pub lp_at: Vec<f64>,
    /// Their positions in points.
    pub lp_points: Vec<f64>,
    /// Ticks of the function axis.
    pub fun_at: Vec<f64>,
    /// Their positions in points.
    pub fun_points: Vec<f64>,
}

/// `rms::nomogram` of a main-effects model: `beta` intercept first, `lp` the
/// fit's linear predictors.
pub fn nomogram_table(
    ms: &ModelSpec,
    spec: &EffectsSpecKwargs,
    beta: &Col<f64>,
    lp: &[f64],
    opts: &NomogramOptions,
) -> Result<NomogramTable, String> {
    if !(opts.maxscale.is_finite() && opts.maxscale > 0.0) {
        return Err(format!("maxscale must be positive, got {}", opts.maxscale));
    }
    if opts.nint == 0 {
        return Err("nint must be positive".into());
    }
    if lp.is_empty() {
        return Err("no linear predictors".into());
    }
    let fun: Option<fn(f64) -> f64> = match opts.fun.as_deref() {
        None => None,
        Some("plogis") => Some(|x| 1.0 / (1.0 + (-x).exp())),
        Some("exp") => Some(f64::exp),
        Some(other) => {
            return Err(format!(
                "unknown fun '{other}' (expected 'plogis' or 'exp')"
            ))
        }
    };
    let nom = ms
        .nomogram(beta, true, lp, &opts.values, opts.maxscale, opts.nint)
        .map_err(|e| format!("{e:?}"))?;
    let mut out = NomogramTable {
        scale: nom.scale,
        intercept: nom.intercept,
        total_points: nom.total_points.clone(),
        lp_at: nom.lp_at.clone(),
        lp_points: nom.lp_points.clone(),
        ..NomogramTable::default()
    };
    for (k, axis) in nom.axes.iter().enumerate() {
        for i in 0..axis.values.len() {
            out.axis.push(axis.name.clone());
            out.value.push(axis.values[i]);
            out.level.push(level_label(spec, k, axis.values[i]));
            out.xbeta.push(axis.xbeta[i]);
            out.points.push(axis.points[i]);
        }
    }
    if let Some(f) = fun {
        let (at, pts) = nom.function_axis(f, opts.nint);
        out.fun_at = at;
        out.fun_points = pts;
    }
    Ok(out)
}

/// Kwargs of `pl_rms_nomogram`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RmsNomogramKwargs {
    /// Specification.
    #[serde(flatten)]
    pub spec: EffectsSpecKwargs,
    /// Nomogram options.
    #[serde(flatten)]
    pub options: NomogramOptions,
}

/// Output dtype of `pl_rms_nomogram`.
#[cfg(feature = "python")]
fn rms_nomogram_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "rms_nomogram".into(),
        DataType::Struct(vec![
            Field::new("axis".into(), list(DataType::String)),
            Field::new("value".into(), list(DataType::Float64)),
            Field::new("level".into(), list(DataType::String)),
            Field::new("xbeta".into(), list(DataType::Float64)),
            Field::new("points".into(), list(DataType::Float64)),
            Field::new("scale".into(), DataType::Float64),
            Field::new("intercept".into(), DataType::Float64),
            Field::new("total_points".into(), list(DataType::Float64)),
            Field::new("lp_at".into(), list(DataType::Float64)),
            Field::new("lp_points".into(), list(DataType::Float64)),
            Field::new("fun_at".into(), list(DataType::Float64)),
            Field::new("fun_points".into(), list(DataType::Float64)),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.rms_nomogram`.
///
/// Input contract as [`rms_summary_fit`]; main effects only. Fits the model
/// and returns the nomogram in long form (one entry per tick of every
/// predictor axis) plus the points, linear-predictor and function axes. A
/// failed fit gives empty lists.
pub fn rms_nomogram_fit(inputs: &[Series], kwargs: &RmsNomogramKwargs) -> PolarsResult<Series> {
    let what = "rms_nomogram";
    if !kwargs.spec.interactions.is_empty() {
        return Err(polars_err!(
            ComputeError: "{}: a nomogram needs a main-effects model (no interactions)", what
        ));
    }
    let fit = effects_fit(inputs, &kwargs.spec, what)?;
    let table = match &fit {
        Some(f) => Some(
            nomogram_table(
                &f.spec,
                &kwargs.spec,
                f.beta(),
                &f.linear_predictors,
                &kwargs.options,
            )
            .map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?,
        ),
        None => None,
    };
    let t = table.unwrap_or_else(|| NomogramTable {
        scale: f64::NAN,
        intercept: f64::NAN,
        ..NomogramTable::default()
    });
    let fields = [
        list_str("axis", t.axis),
        list_f64("value", t.value),
        Series::new("level".into(), [Series::new("item".into(), t.level)]),
        list_f64("xbeta", t.xbeta),
        list_f64("points", t.points),
        Series::new("scale".into(), [t.scale]),
        Series::new("intercept".into(), [t.intercept]),
        list_f64("total_points", t.total_points),
        list_f64("lp_at", t.lp_at),
        list_f64("lp_points", t.lp_points),
        list_f64("fun_at", t.fun_at),
        list_f64("fun_points", t.fun_points),
        Series::new(
            "n_observations".into(),
            [fit.as_ref().map(|f| f.n_observations() as u32)],
        ),
    ];
    StructChunked::from_series("rms_nomogram".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms nomogram. inputs[0] = y, inputs[1..] = predictor columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_nomogram_output_dtype)]
fn pl_rms_nomogram(inputs: &[Series], kwargs: RmsNomogramKwargs) -> PolarsResult<Series> {
    rms_nomogram_fit(inputs, &kwargs)
}
