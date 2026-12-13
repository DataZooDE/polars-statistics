//! Percentile bootstrap confidence intervals wrapping `anofox_statistics::resampling`.
//!
//! `bootstrap_mean_ci` exposes the crate's IID / stationary / circular-block mean
//! bootstrap directly. `bootstrap_ci` exposes a fixed `statistic` dispatch
//! ("mean" | "median" | "std") built from native Rust closures, since the
//! upstream `bootstrap_ci<F: Fn(&[f64]) -> f64>` takes a generic Rust closure
//! that cannot cross the Python FFI boundary (see the phase's threat model and
//! CONTEXT.md for the scope-limit rationale). The "mean" arm reuses exactly the
//! same closure expression `anofox_statistics::bootstrap_mean_ci` uses
//! internally, so the two builders produce bit-identical replicates for the
//! same seed.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    bootstrap_ci, bootstrap_ci_with_options, bootstrap_mean_ci, bootstrap_mean_ci_with_options,
    BootstrapCIOptions, BootstrapCIResult, BootstrapMethod, StatError,
};

use super::forecast::parse_bootstrap_method;

use crate::expressions::output_types::bootstrap_ci_output;
#[cfg(feature = "python")]
use crate::expressions::output_types::bootstrap_ci_output_dtype;

/// Sample median via `f64::total_cmp` sort (NaN-safe ordering); middle value for
/// odd length, mean of the two middle values for even length.
fn median_of(s: &[f64]) -> f64 {
    if s.is_empty() {
        return f64::NAN;
    }
    let mut v = s.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Sample standard deviation (denominator `n - 1`); NaN for fewer than 2 values.
fn std_of(s: &[f64]) -> f64 {
    let n = s.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = s.iter().sum::<f64>() / n as f64;
    let var = s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    var.sqrt()
}

/// Read the optional trailing `(method, block_length)` pair at `inputs[idx]`,
/// `inputs[idx + 1]`. `Ok(None)` when absent or the method is null (legacy
/// behaviour); `Ok(Some(Err(..)))` for an unknown method / invalid block length.
fn trailing_method(
    inputs: &[Series],
    idx: usize,
) -> PolarsResult<Option<Result<BootstrapMethod, StatError>>> {
    let Some(method_s) = inputs.get(idx) else {
        return Ok(None);
    };
    let Some(name) = method_s.str()?.get(0) else {
        return Ok(None);
    };
    let block_length = match inputs.get(idx + 1) {
        Some(s) => super::inputs::as_f64(s)?.get(0).unwrap_or(1.0),
        None => 1.0,
    };
    Ok(Some(parse_bootstrap_method(name, block_length).ok_or_else(
        || {
            StatError::InvalidParameter(format!(
                "invalid bootstrap method {name:?} / block_length {block_length}"
            ))
        },
    )))
}

fn ci_struct(
    result: Result<BootstrapCIResult, StatError>,
    conf_level: f64,
    n_bootstrap: usize,
    name: &str,
) -> PolarsResult<Series> {
    match result {
        Ok(r) => bootstrap_ci_output(
            r.estimate,
            r.se,
            r.conf_int_lower,
            r.conf_int_upper,
            r.conf_level,
            r.n_bootstrap as u32,
            name,
        ),
        Err(_) => bootstrap_ci_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            conf_level,
            n_bootstrap as u32,
            name,
        ),
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_bootstrap_mean_ci`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series). `inputs[1]`: n_bootstrap (u32, default 1000).
/// `inputs[2]`: conf_level (f64, default 0.95). `inputs[3]`: block_length (u32,
/// default 0 = IID; 1 = stationary bootstrap, expected block length 1; >1 =
/// circular block bootstrap with that block length). `inputs[4]`: seed (u64,
/// nullable). Optional trailing `inputs[5]`: method (String, nullable: "iid" |
/// "stationary" | "circular" | "moving_block") and `inputs[6]`: block_length (f64,
/// the expected block length for "stationary", an integer block length for the
/// fixed-block schemes). When `inputs[5]` is absent or null, `inputs[3]` selects the
/// scheme as before, so older callers get identical results.
pub fn bootstrap_mean_ci_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let n_bootstrap = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1000) as usize;
    let conf_level = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.95);
    let block_length = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;
    let seed = inputs[4].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    let result = match trailing_method(inputs, 5)? {
        None => bootstrap_mean_ci(&x_vec, n_bootstrap, conf_level, block_length, seed),
        Some(Err(e)) => Err(e),
        Some(Ok(method)) => bootstrap_mean_ci_with_options(
            &x_vec,
            &BootstrapCIOptions {
                n_bootstrap,
                conf_level,
                method,
                seed,
            },
        ),
    };
    ci_struct(result, conf_level, n_bootstrap, "bootstrap_mean_ci")
}

/// Percentile bootstrap confidence interval for the mean, with IID / stationary /
/// circular-block resampling selected via `block_length`.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=bootstrap_ci_output_dtype)]
fn pl_bootstrap_mean_ci(inputs: &[Series]) -> PolarsResult<Series> {
    bootstrap_mean_ci_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_bootstrap_ci`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series). `inputs[1]`: statistic ("mean" | "median" |
/// "std"; any other value yields an all-NaN struct). `inputs[2]`: n_bootstrap
/// (u32, default 1000). `inputs[3]`: conf_level (f64, default 0.95).
/// `inputs[4]`: seed (u64, nullable). Optional trailing `inputs[5]`: method
/// (String, nullable: "iid" | "stationary" | "circular" | "moving_block"; absent,
/// null or "iid" is the IID bootstrap as before) and `inputs[6]`: block_length (f64).
pub fn bootstrap_ci_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let statistic_str = inputs[1].str()?.get(0).unwrap_or("mean");
    let n_bootstrap = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(1000) as usize;
    let conf_level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let seed = inputs[4].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    let method = match trailing_method(inputs, 5)? {
        None | Some(Ok(BootstrapMethod::Iid)) => None,
        Some(other) => Some(other),
    };

    // Exactly upstream's own mean closure (anofox_statistics::bootstrap_mean_ci), so
    // the "mean" arm is bit-identical to bootstrap_mean_ci for the same seed and scheme.
    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let run = |stat: &dyn Fn(&[f64]) -> f64| match &method {
        None => bootstrap_ci(&x_vec, stat, n_bootstrap, conf_level, seed),
        Some(Err(_)) => Err(StatError::InvalidParameter(
            "invalid bootstrap method / block_length".into(),
        )),
        Some(Ok(m)) => bootstrap_ci_with_options(
            &x_vec,
            stat,
            &BootstrapCIOptions {
                n_bootstrap,
                conf_level,
                method: *m,
                seed,
            },
        ),
    };
    let result = match statistic_str {
        "mean" => run(&mean),
        "median" => run(&median_of),
        "std" => run(&std_of),
        _ => Err(StatError::InvalidParameter(format!(
            "unknown statistic {statistic_str:?}"
        ))),
    };
    ci_struct(result, conf_level, n_bootstrap, "bootstrap_ci")
}

/// Percentile bootstrap confidence interval for a fixed statistic ("mean" |
/// "median" | "std"). A deliberate scope limit (see the phase threat model):
/// upstream's generic `bootstrap_ci<F: Fn(&[f64]) -> f64>` takes a native Rust
/// closure and cannot accept an arbitrary Python callable across the FFI
/// boundary without a GIL-reentrancy hazard inside Polars' multithreaded
/// group_by.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=bootstrap_ci_output_dtype)]
fn pl_bootstrap_ci(inputs: &[Series]) -> PolarsResult<Series> {
    bootstrap_ci_fit(inputs)
}
