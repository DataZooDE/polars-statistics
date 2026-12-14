//! TOST (Two One-Sided Tests) equivalence testing expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    tost_bootstrap, tost_correlation, tost_prop_one, tost_prop_two, tost_t_test_one_sample,
    tost_t_test_paired, tost_t_test_two_sample, tost_wilcoxon_paired, tost_wilcoxon_two_sample,
    tost_yuen, CorrelationTostMethod, EquivalenceBounds,
};

#[cfg(feature = "python")]
use crate::expressions::output_types::tost_output_dtype;

/// Values of one TOST output row, in schema order (see `tost_output_dtype`).
struct TostRow {
    estimate: f64,
    ci: (f64, f64),
    bounds: (f64, f64),
    tost_p_value: f64,
    equivalent: bool,
    alpha: f64,
    n: u32,
    lower: (f64, f64),
    upper: (f64, f64),
    df: f64,
}

/// Build the one-row TOST output struct.
fn tost_row_output(r: &TostRow, name: &str) -> PolarsResult<Series> {
    let fields = [
        Series::new("estimate".into(), &[r.estimate]),
        Series::new("ci_lower".into(), &[r.ci.0]),
        Series::new("ci_upper".into(), &[r.ci.1]),
        Series::new("bound_lower".into(), &[r.bounds.0]),
        Series::new("bound_upper".into(), &[r.bounds.1]),
        Series::new("tost_p_value".into(), &[r.tost_p_value]),
        Series::new("equivalent".into(), &[r.equivalent]),
        Series::new("alpha".into(), &[r.alpha]),
        Series::new("n".into(), &[r.n]),
        // Appended in 0.11.0
        Series::new("lower_statistic".into(), &[r.lower.0]),
        Series::new("lower_p_value".into(), &[r.lower.1]),
        Series::new("upper_statistic".into(), &[r.upper.0]),
        Series::new("upper_p_value".into(), &[r.upper.1]),
        Series::new("df".into(), &[r.df]),
    ];
    let df = StructChunked::from_series(name.into(), 1, fields.iter())?;
    Ok(df.into_series())
}

/// Create the TOST output from an upstream `TostResult`.
///
/// `lower_statistic` / `lower_p_value` are the one-sided test of H0: effect <=
/// bound_lower, `upper_statistic` / `upper_p_value` that of H0: effect >= bound_upper
/// (`tost_p_value` is the larger p-value). `df` is NaN where upstream has none
/// (proportion, Wilcoxon and bootstrap TOST).
fn tost_output(result: &anofox_statistics::TostResult, name: &str) -> PolarsResult<Series> {
    tost_row_output(
        &TostRow {
            estimate: result.estimate,
            ci: result.ci,
            bounds: result.bounds,
            tost_p_value: result.tost_p_value,
            equivalent: result.equivalent,
            alpha: result.alpha,
            n: result.n as u32,
            lower: (result.lower_test.statistic, result.lower_test.p_value),
            upper: (result.upper_test.statistic, result.upper_test.p_value),
            df: result.df.unwrap_or(f64::NAN),
        },
        name,
    )
}

/// Create the error TOST output: NaN everywhere, `equivalent = false`, `n = 0`.
fn tost_error_output(name: &str) -> PolarsResult<Series> {
    let nan = f64::NAN;
    tost_row_output(
        &TostRow {
            estimate: nan,
            ci: (nan, nan),
            bounds: (nan, nan),
            tost_p_value: nan,
            equivalent: false,
            alpha: nan,
            n: 0,
            lower: (nan, nan),
            upper: (nan, nan),
            df: nan,
        },
        name,
    )
}

/// Parse bounds from string
fn parse_bounds(bounds_type: &str, delta: f64, lower: f64, upper: f64) -> EquivalenceBounds {
    match bounds_type.to_lowercase().as_str() {
        "raw" => EquivalenceBounds::Raw { lower, upper },
        "cohen_d" | "cohend" => EquivalenceBounds::CohenD { d: delta },
        _ => EquivalenceBounds::Symmetric { delta },
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_t_test_one_sample` expression shim.
pub fn tost_t_test_one_sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let mu = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_t_test_one_sample(&x_vec, mu, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_one_sample"),
        Err(_) => tost_error_output("tost_one_sample"),
    }
}

/// One-sample TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_t_test_one_sample(inputs: &[Series]) -> PolarsResult<Series> {
    tost_t_test_one_sample_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_t_test_two_sample` expression shim.
pub fn tost_t_test_two_sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);
    let pooled = inputs[7].bool()?.get(0).unwrap_or(false);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_t_test_two_sample(&x_vec, &y_vec, &bounds, alpha, pooled) {
        Ok(result) => tost_output(&result, "tost_two_sample"),
        Err(_) => tost_error_output("tost_two_sample"),
    }
}

/// Two-sample TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_t_test_two_sample(inputs: &[Series]) -> PolarsResult<Series> {
    tost_t_test_two_sample_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_t_test_paired` expression shim.
pub fn tost_t_test_paired_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_t_test_paired(&x_vec, &y_vec, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_paired"),
        Err(_) => tost_error_output("tost_paired"),
    }
}

/// Paired-samples TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_t_test_paired(inputs: &[Series]) -> PolarsResult<Series> {
    tost_t_test_paired_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_correlation` expression shim.
pub fn tost_correlation_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let method_str = inputs[2].str()?.get(0).unwrap_or("pearson");
    let rho_null = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.0);
    let bounds_type = inputs[4].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.3);
    let lower = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(-0.3);
    let upper = super::inputs::as_f64(&inputs[7])?.get(0).unwrap_or(0.3);
    let alpha = super::inputs::as_f64(&inputs[8])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let method = match method_str.to_lowercase().as_str() {
        "spearman" => CorrelationTostMethod::Spearman,
        _ => CorrelationTostMethod::Pearson,
    };

    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_correlation(&x_vec, &y_vec, rho_null, &bounds, alpha, method) {
        Ok(result) => tost_output(&result, "tost_correlation"),
        Err(_) => tost_error_output("tost_correlation"),
    }
}

/// Correlation TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_correlation(inputs: &[Series]) -> PolarsResult<Series> {
    tost_correlation_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_prop_one` expression shim.
pub fn tost_prop_one_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let successes = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let n = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let p0 = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.5);
    let bounds_type = inputs[3].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.1);
    let lower = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(-0.1);
    let upper = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.1);
    let alpha = super::inputs::as_f64(&inputs[7])?.get(0).unwrap_or(0.05);

    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_prop_one(successes, n, p0, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_prop_one"),
        Err(_) => tost_error_output("tost_prop_one"),
    }
}

/// One-proportion TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_prop_one(inputs: &[Series]) -> PolarsResult<Series> {
    tost_prop_one_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_prop_two` expression shim.
pub fn tost_prop_two_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let successes1 = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let n1 = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let successes2 = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let n2 = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(1) as usize;
    let bounds_type = inputs[4].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.1);
    let lower = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(-0.1);
    let upper = super::inputs::as_f64(&inputs[7])?.get(0).unwrap_or(0.1);
    let alpha = super::inputs::as_f64(&inputs[8])?.get(0).unwrap_or(0.05);

    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_prop_two(successes1, n1, successes2, n2, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_prop_two"),
        Err(_) => tost_error_output("tost_prop_two"),
    }
}

/// Two-proportion TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_prop_two(inputs: &[Series]) -> PolarsResult<Series> {
    tost_prop_two_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_wilcoxon_paired` expression shim.
pub fn tost_wilcoxon_paired_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_wilcoxon_paired(&x_vec, &y_vec, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_wilcoxon_paired"),
        Err(_) => tost_error_output("tost_wilcoxon_paired"),
    }
}

/// Wilcoxon paired-samples TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_wilcoxon_paired(inputs: &[Series]) -> PolarsResult<Series> {
    tost_wilcoxon_paired_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_wilcoxon_two_sample` expression shim.
pub fn tost_wilcoxon_two_sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_wilcoxon_two_sample(&x_vec, &y_vec, &bounds, alpha) {
        Ok(result) => tost_output(&result, "tost_wilcoxon_two_sample"),
        Err(_) => tost_error_output("tost_wilcoxon_two_sample"),
    }
}

/// Wilcoxon two-sample TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_wilcoxon_two_sample(inputs: &[Series]) -> PolarsResult<Series> {
    tost_wilcoxon_two_sample_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_bootstrap` expression shim.
pub fn tost_bootstrap_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let bounds_type = inputs[2].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.05);
    let n_bootstrap = super::inputs::as_u32(&inputs[7])?.get(0).unwrap_or(1000) as usize;
    let seed = inputs[8].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_bootstrap(&x_vec, &y_vec, &bounds, alpha, n_bootstrap, seed) {
        Ok(result) => tost_output(&result, "tost_bootstrap"),
        Err(_) => tost_error_output("tost_bootstrap"),
    }
}

/// Bootstrap TOST equivalence test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_bootstrap(inputs: &[Series]) -> PolarsResult<Series> {
    tost_bootstrap_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_tost_yuen` expression shim.
pub fn tost_yuen_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let trim = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.2);
    let bounds_type = inputs[3].str()?.get(0).unwrap_or("symmetric");
    let delta = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.5);
    let lower = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(-0.5);
    let upper = super::inputs::as_f64(&inputs[6])?.get(0).unwrap_or(0.5);
    let alpha = super::inputs::as_f64(&inputs[7])?.get(0).unwrap_or(0.05);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();
    let bounds = parse_bounds(bounds_type, delta, lower, upper);

    match tost_yuen(&x_vec, &y_vec, &bounds, alpha, trim) {
        Ok(result) => tost_output(&result, "tost_yuen"),
        Err(_) => tost_error_output("tost_yuen"),
    }
}

/// Yuen TOST equivalence test (trimmed means)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tost_output_dtype)]
fn pl_tost_yuen(inputs: &[Series]) -> PolarsResult<Series> {
    tost_yuen_fit(inputs)
}
