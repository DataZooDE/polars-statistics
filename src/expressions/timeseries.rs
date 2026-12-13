//! Time-series diagnostics wrapping `anofox_statistics::timeseries` (crate 0.10.1):
//! sample ACF / PACF (R `acf` / `pacf`), the Ljung-Box and Box-Pierce portmanteau
//! tests (R `Box.test`) and the Durbin-Watson test with an exact p-value
//! (R `lmtest::dwtest`).

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    acf, box_pierce, durbin_watson_test, ljung_box, pacf, AcfResult, Alternative,
    PortmanteauResult, StatError,
};

#[cfg(feature = "python")]
use crate::expressions::output_types::stats_output_dtype;
use crate::expressions::output_types::{generic_stats_output, struct_output};

fn parse_alternative(s: &str) -> Alternative {
    match s.to_lowercase().as_str() {
        "less" => Alternative::Less,
        "two-sided" | "two_sided" | "two.sided" => Alternative::TwoSided,
        _ => Alternative::Greater,
    }
}

fn series_vec(s: &Series) -> PolarsResult<Vec<f64>> {
    Ok(super::inputs::as_f64(s)?.into_no_null_iter().collect())
}

/// R's default `lag.max = floor(10 * log10(n))`, capped at `n - 1`.
fn default_max_lag(n: usize) -> usize {
    if n < 2 {
        return 1;
    }
    ((10.0 * (n as f64).log10()).floor() as usize).min(n - 1)
}

/// Output dtype of `acf` / `pacf`:
/// struct{lags: List[UInt32], values: List[Float64], conf_bound: f64, n: u32}.
#[cfg(feature = "python")]
fn acf_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("lags".into(), DataType::List(Box::new(DataType::UInt32))),
        Field::new("values".into(), DataType::List(Box::new(DataType::Float64))),
        Field::new("conf_bound".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
    ];
    Ok(Field::new("acf".into(), DataType::Struct(fields)))
}

fn acf_output(result: Result<AcfResult, StatError>, name: &str) -> PolarsResult<Series> {
    let (lags, values, bound, n): (Vec<u32>, Vec<f64>, f64, Option<u32>) = match result {
        Ok(r) => (
            r.lags.iter().map(|&l| l as u32).collect(),
            r.values,
            r.conf_bound,
            Some(r.n as u32),
        ),
        Err(_) => (Vec::new(), Vec::new(), f64::NAN, None),
    };
    struct_output(
        name,
        &[
            Series::new("lags".into(), [Series::new("".into(), &lags)]),
            Series::new("values".into(), [Series::new("".into(), &values)]),
            Series::new("conf_bound".into(), &[bound]),
            Series::new("n".into(), &[n]),
        ],
    )
}

/// Read `(x, max_lag)` for `acf` / `pacf`: `inputs[0]` x (f64), `inputs[1]` max_lag
/// (u32, nullable; null = R's default `floor(10 * log10(n))`, capped at `n - 1`).
fn acf_inputs(inputs: &[Series]) -> PolarsResult<(Vec<f64>, usize)> {
    let x = series_vec(&inputs[0])?;
    let max_lag = super::inputs::as_u32(&inputs[1])?
        .get(0)
        .map(|l| l as usize)
        .unwrap_or_else(|| default_max_lag(x.len()));
    Ok((x, max_lag))
}

/// Public Rust-callable variant. Same input contract as the `pl_acf` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series, in time order). `inputs[1]`: max_lag (u32, nullable;
/// null = R's default `floor(10 * log10(n))`, capped at `n - 1`).
///
/// Sample autocorrelations at lags `0..=max_lag` (R `acf(x, lag.max, plot = FALSE)`)
/// and the white-noise bound `qnorm(0.975) / sqrt(n)`. Errors (fewer than 2
/// observations, `max_lag >= n`, non-finite values) give empty lists.
pub fn acf_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (x, max_lag) = acf_inputs(inputs)?;
    acf_output(acf(&x, max_lag), "acf")
}

/// Sample autocorrelation function.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=acf_output_dtype)]
fn pl_acf(inputs: &[Series]) -> PolarsResult<Series> {
    acf_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_pacf` expression shim.
///
/// # Input contract
/// As [`acf_fit`]. Partial autocorrelations at lags `1..=max_lag` by the
/// Durbin-Levinson recursion (R `pacf(x, lag.max, plot = FALSE)`); `max_lag` must
/// be at least 1.
pub fn pacf_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (x, max_lag) = acf_inputs(inputs)?;
    acf_output(pacf(&x, max_lag), "pacf")
}

/// Sample partial autocorrelation function.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=acf_output_dtype)]
fn pl_pacf(inputs: &[Series]) -> PolarsResult<Series> {
    pacf_fit(inputs)
}

/// Output dtype of `ljung_box` / `box_pierce`:
/// struct{statistic: f64, df: f64, p_value: f64}.
#[cfg(feature = "python")]
fn portmanteau_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new("portmanteau".into(), DataType::Struct(fields)))
}

fn portmanteau(
    inputs: &[Series],
    f: fn(&[f64], usize, usize) -> Result<PortmanteauResult, StatError>,
    name: &str,
) -> PolarsResult<Series> {
    let x = series_vec(&inputs[0])?;
    let lag = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let fitdf = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let (stat, df, p) = f(&x, lag, fitdf)
        .map(|r| (r.statistic, r.df, r.p_value))
        .unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    struct_output(
        name,
        &[
            Series::new("statistic".into(), &[stat]),
            Series::new("df".into(), &[df]),
            Series::new("p_value".into(), &[p]),
        ],
    )
}

/// Public Rust-callable variant. Same input contract as the `pl_ljung_box` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series, in time order). `inputs[1]`: lag (u32, default 1).
/// `inputs[2]`: fitdf (u32, default 0; the number of fitted ARMA parameters
/// subtracted from the degrees of freedom).
///
/// Ljung-Box test, R `Box.test(x, lag, type = "Ljung-Box", fitdf)`. Errors
/// (`lag == 0`, `fitdf >= lag`, `lag >= n`, non-finite values) give all NaN.
pub fn ljung_box_fit(inputs: &[Series]) -> PolarsResult<Series> {
    portmanteau(inputs, ljung_box, "ljung_box")
}

/// Ljung-Box portmanteau test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=portmanteau_output_dtype)]
fn pl_ljung_box(inputs: &[Series]) -> PolarsResult<Series> {
    ljung_box_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_box_pierce` expression shim.
///
/// # Input contract
/// As [`ljung_box_fit`]. Box-Pierce test, R `Box.test(x, lag, type = "Box-Pierce", fitdf)`.
pub fn box_pierce_fit(inputs: &[Series]) -> PolarsResult<Series> {
    portmanteau(inputs, box_pierce, "box_pierce")
}

/// Box-Pierce portmanteau test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=portmanteau_output_dtype)]
fn pl_box_pierce(inputs: &[Series]) -> PolarsResult<Series> {
    box_pierce_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_durbin_watson_test`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: residuals (f64, in time order). `inputs[1]`: alternative (String,
/// "greater" (default, positive autocorrelation) | "less" | "two-sided").
/// `inputs[2]`: exact (bool, nullable; null = exact when `n < 100`, as dwtest).
/// `inputs[3]`: with_intercept (bool, default true; prepends a column of ones to
/// the design matrix). `inputs[4..]`: the regressor columns of the fitted model
/// (same length as the residuals).
///
/// Durbin-Watson test, R `lmtest::dwtest`: exact p-value by Imhof's method over the
/// eigenvalues of `M A M`, or the normal approximation. Errors (no design column,
/// length mismatch, rank-deficient design, all-zero residuals) give NaN.
pub fn durbin_watson_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let resid = series_vec(&inputs[0])?;
    let alternative = parse_alternative(inputs[1].str()?.get(0).unwrap_or("greater"));
    let exact = inputs[2].bool()?.get(0);
    let with_intercept = inputs[3].bool()?.get(0).unwrap_or(true);

    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(inputs.len().saturating_sub(3));
    if with_intercept {
        cols.push(vec![1.0; resid.len()]);
    }
    for s in &inputs[4..] {
        cols.push(series_vec(s)?);
    }
    let col_refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();

    match durbin_watson_test(&resid, &col_refs, alternative, exact) {
        Ok(r) => generic_stats_output(
            r.statistic.unwrap_or(f64::NAN),
            r.p_value.unwrap_or(f64::NAN),
            "durbin_watson_test",
        ),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "durbin_watson_test"),
    }
}

/// Durbin-Watson test for autocorrelation of regression residuals.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_durbin_watson_test(inputs: &[Series]) -> PolarsResult<Series> {
    durbin_watson_test_fit(inputs)
}
