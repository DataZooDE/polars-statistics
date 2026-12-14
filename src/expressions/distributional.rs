//! Distributional test expressions (normality tests, etc.).

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{dagostino_k_squared, jarque_bera, shapiro_wilk};

use crate::expressions::output_types::{
    f64_struct_output, generic_stats_output, jarque_bera_output,
};
#[cfg(feature = "python")]
use crate::expressions::output_types::{jarque_bera_output_dtype, stats_output_dtype};

/// Public Rust-callable variant. Same input contract as the `pl_shapiro_wilk` expression shim.
pub fn shapiro_wilk_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    match shapiro_wilk(&x_vec) {
        Ok(result) => generic_stats_output(result.statistic, result.p_value, "shapiro_wilk"),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "shapiro_wilk"),
    }
}

/// Shapiro-Wilk test for normality
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_shapiro_wilk(inputs: &[Series]) -> PolarsResult<Series> {
    shapiro_wilk_fit(inputs)
}

/// Field names of the `dagostino` output struct (all Float64); `z_skewness`,
/// `z_kurtosis` appended in 0.11.0.
const DAGOSTINO_FIELDS: [&str; 4] = ["statistic", "p_value", "z_skewness", "z_kurtosis"];

/// Output dtype of `dagostino`: struct{statistic, p_value, z_skewness, z_kurtosis}
/// (all f64).
#[cfg(feature = "python")]
fn dagostino_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = DAGOSTINO_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_dagostino` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series).
///
/// Returns struct{statistic, p_value, z_skewness, z_kurtosis}: the omnibus
/// `K^2 = z_skewness^2 + z_kurtosis^2` with its chi-square(2) p-value, the skewness
/// z-score of D'Agostino (1970) (R `moments::agostino.test` `z`) and the kurtosis
/// z-score of Anscombe & Glynn (1983) (R `moments::anscombe.test` `z`); all NaN on error.
pub fn dagostino_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    let vals = match dagostino_k_squared(&x_vec) {
        Ok(r) => [r.statistic, r.p_value, r.z_skewness, r.z_kurtosis],
        Err(_) => [f64::NAN; 4],
    };
    let fields: Vec<(&str, f64)> = DAGOSTINO_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("dagostino", &fields)
}

/// D'Agostino K-squared test for normality
#[cfg(feature = "python")]
#[polars_expr(output_type_func=dagostino_output_dtype)]
fn pl_dagostino(inputs: &[Series]) -> PolarsResult<Series> {
    dagostino_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_jarque_bera` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series).
pub fn jarque_bera_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    match jarque_bera(&x_vec) {
        Ok(result) => jarque_bera_output(
            result.statistic,
            result.p_value,
            result.skewness,
            result.kurtosis,
            result.n as u32,
            "jarque_bera",
        ),
        Err(_) => jarque_bera_output(f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0, "jarque_bera"),
    }
}

/// Jarque-Bera test for normality: asymptotic chi-squared(2) test on sample
/// skewness and excess kurtosis (population moments), matching R
/// `tseries::jarque.bera.test`. Requires at least 3 finite, non-constant values.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=jarque_bera_output_dtype)]
fn pl_jarque_bera(inputs: &[Series]) -> PolarsResult<Series> {
    jarque_bera_fit(inputs)
}
