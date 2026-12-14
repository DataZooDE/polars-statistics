//! Causal mediation analysis expressions (`ps.mediate`,
//! `ps.mediate_summary`), backed by
//! `anofox_regression::solvers::mediation::mediate` — the linear,
//! no-interaction case of R's `mediation::mediate` (continuous mediator and
//! outcome, one treatment, optional covariates).
//!
//! `args` are `[y, m, x, *covariates]`. Rows with a null / non-finite value in
//! any of them are dropped from both models.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::solvers::mediation::{
    mediate, BootCi, MediationEffect, MediationMethod, MediationOptions, MediationResult,
};

#[cfg(feature = "python")]
use crate::expressions::penalized_glm::inference_summary_output_dtype;
use crate::expressions::penalized_glm::{inference_summary_nan_output, inference_summary_output};

/// Named kwargs of the mediation expressions.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct MediationKwargs {
    /// `"bootstrap"` (default), `"sobel"` or `"quasi_bayesian"`.
    pub method: String,
    /// Bootstrap interval: `"percentile"` (default) or `"bca"`.
    pub boot_ci: String,
    /// Bootstrap resamples / Monte Carlo draws (>= 2).
    pub n_sims: usize,
    /// Seed of the resampling / Monte Carlo generator.
    pub seed: u64,
    /// Confidence level of the intervals.
    pub conf_level: f64,
    /// Treatment value of the contrast (`treat.value`).
    pub treat_value: f64,
    /// Control value of the contrast (`control.value`).
    pub control_value: f64,
}

impl Default for MediationKwargs {
    fn default() -> Self {
        Self {
            method: "bootstrap".to_string(),
            boot_ci: "percentile".to_string(),
            n_sims: 1000,
            seed: 42,
            conf_level: 0.95,
            treat_value: 1.0,
            control_value: 0.0,
        }
    }
}

/// Parse a mediation inference method.
pub fn parse_mediation_method(s: &str) -> Result<MediationMethod, String> {
    match s.to_ascii_lowercase().as_str() {
        "bootstrap" | "boot" => Ok(MediationMethod::Bootstrap),
        "sobel" | "delta" => Ok(MediationMethod::Sobel),
        "quasi_bayesian" | "quasibayesian" | "monte_carlo" => Ok(MediationMethod::QuasiBayesian),
        other => Err(format!(
            "unknown mediation method \"{other}\" (expected \"bootstrap\", \"sobel\" or \
             \"quasi_bayesian\")"
        )),
    }
}

/// Parse a bootstrap interval type.
pub fn parse_boot_ci(s: &str) -> Result<BootCi, String> {
    match s.to_ascii_lowercase().as_str() {
        "percentile" | "perc" => Ok(BootCi::Percentile),
        "bca" => Ok(BootCi::Bca),
        other => Err(format!(
            "unknown boot_ci \"{other}\" (expected \"percentile\" or \"bca\")"
        )),
    }
}

/// Validate the options and build [`MediationOptions`].
#[allow(clippy::too_many_arguments)]
pub fn mediation_options(
    method: &str,
    boot_ci: &str,
    n_sims: usize,
    seed: u64,
    conf_level: f64,
    treat_value: f64,
    control_value: f64,
) -> Result<MediationOptions, String> {
    if n_sims < 2 {
        return Err(format!("n_sims must be >= 2, got {n_sims}"));
    }
    if !(conf_level > 0.0 && conf_level < 1.0) {
        return Err(format!("conf_level must be in (0, 1), got {conf_level}"));
    }
    if !(treat_value.is_finite() && control_value.is_finite()) || treat_value == control_value {
        return Err(format!(
            "treat_value and control_value must be finite and differ, got {treat_value} and \
             {control_value}"
        ));
    }
    Ok(MediationOptions::default()
        .method(parse_mediation_method(method)?)
        .boot_ci(parse_boot_ci(boot_ci)?)
        .n_sims(n_sims)
        .seed(seed)
        .conf_level(conf_level)
        .treat_value(treat_value)
        .control_value(control_value))
}

const EFFECTS: [&str; 4] = ["acme", "ade", "total", "prop_mediated"];
const EFFECT_PARTS: [&str; 6] = [
    "",
    "_std_error",
    "_statistic",
    "_p_value",
    "_ci_lower",
    "_ci_upper",
];
const MED_SCALARS: [&str; 5] = [
    "a",
    "b",
    "c_prime",
    "r_squared_mediator",
    "r_squared_outcome",
];

/// Output schema of `pl_mediate`.
pub fn mediate_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = Vec::new();
    for e in EFFECTS {
        for part in EFFECT_PARTS {
            fields.push(Field::new(format!("{e}{part}").into(), DataType::Float64));
        }
    }
    for n in MED_SCALARS {
        fields.push(Field::new(n.into(), DataType::Float64));
    }
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    fields.push(Field::new("n_sims".into(), DataType::UInt32));
    Ok(Field::new("mediate".into(), DataType::Struct(fields)))
}

fn effect_values(e: &MediationEffect) -> [f64; 6] {
    [
        e.estimate,
        e.std_error,
        e.statistic,
        e.p_value,
        e.conf_low,
        e.conf_high,
    ]
}

fn run(inputs: &[Series], kwargs: &MediationKwargs) -> PolarsResult<Option<MediationResult>> {
    let options = mediation_options(
        &kwargs.method,
        &kwargs.boot_ci,
        kwargs.n_sims,
        kwargs.seed,
        kwargs.conf_level,
        kwargs.treat_value,
        kwargs.control_value,
    )
    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let vals = |s: &Series| -> PolarsResult<Vec<f64>> {
        let ca = super::inputs::as_f64(s)?;
        Ok((0..ca.len())
            .map(|i| ca.get(i).unwrap_or(f64::NAN))
            .collect())
    };
    let y = vals(&inputs[0])?;
    let m = vals(&inputs[1])?;
    let x = vals(&inputs[2])?;
    let covs = inputs[3..]
        .iter()
        .map(vals)
        .collect::<PolarsResult<Vec<_>>>()?;
    Ok(mediate(&y, &m, &x, &covs, &options).ok())
}

/// Public Rust-callable variant of `ps.mediate`. Per effect (`acme`, `ade`,
/// `total`, `prop_mediated`) the estimate and its `_std_error`,
/// `_statistic` (Sobel only; NaN for the resampling methods), `_p_value`,
/// `_ci_lower` / `_ci_upper`; then the path coefficients `a`, `b`,
/// `c_prime`, both models' R², the complete rows and the draws used. A data /
/// engine failure (e.g. a constant treatment) returns the NaN struct.
pub fn mediate_fit(inputs: &[Series], kwargs: &MediationKwargs) -> PolarsResult<Series> {
    let r = run(inputs, kwargs)?;
    let mut cols: Vec<Series> = Vec::new();
    let nan_effect = [f64::NAN; 6];
    let effects: [[f64; 6]; 4] = match &r {
        Some(r) => [
            effect_values(&r.acme),
            effect_values(&r.ade),
            effect_values(&r.total),
            effect_values(&r.prop_mediated),
        ],
        None => [nan_effect; 4],
    };
    for (e, v) in EFFECTS.iter().zip(effects) {
        for (part, x) in EFFECT_PARTS.iter().zip(v) {
            cols.push(Series::new(format!("{e}{part}").into(), &[x]));
        }
    }
    let scalars = match &r {
        Some(r) => [
            r.a,
            r.b,
            r.c_prime,
            r.r_squared_mediator,
            r.r_squared_outcome,
        ],
        None => [f64::NAN; 5],
    };
    for (n, v) in MED_SCALARS.iter().zip(scalars) {
        cols.push(Series::new((*n).into(), &[v]));
    }
    let (n_obs, n_sims) = r.as_ref().map_or((0, 0), |r| (r.n_obs, r.n_sims));
    cols.push(Series::new("n_observations".into(), &[n_obs as u32]));
    cols.push(Series::new("n_sims".into(), &[n_sims as u32]));
    StructChunked::from_series("mediate".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Mediation analysis expression (`ps.mediate`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mediate_output_dtype)]
fn pl_mediate(inputs: &[Series], kwargs: MediationKwargs) -> PolarsResult<Series> {
    mediate_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of `ps.mediate_summary`: the tidy effects
/// table, one row per effect (`acme`, `ade`, `total`, `prop_mediated`).
pub fn mediate_summary_fit(inputs: &[Series], kwargs: &MediationKwargs) -> PolarsResult<Series> {
    let Some(r) = run(inputs, kwargs)? else {
        return inference_summary_nan_output();
    };
    let effects = [&r.acme, &r.ade, &r.total, &r.prop_mediated];
    let col = |k: usize| -> Vec<f64> { effects.iter().map(|e| effect_values(e)[k]).collect() };
    inference_summary_output(
        EFFECTS.iter().map(|s| s.to_string()).collect(),
        col(0),
        col(1),
        col(2),
        col(3),
        col(4),
        col(5),
    )
}

/// Mediation effects table expression (`ps.mediate_summary`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=inference_summary_output_dtype)]
fn pl_mediate_summary(inputs: &[Series], kwargs: MediationKwargs) -> PolarsResult<Series> {
    mediate_summary_fit(inputs, &kwargs)
}
