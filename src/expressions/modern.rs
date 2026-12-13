//! Modern statistical test expressions (Energy Distance, MMD).

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    energy_distance_test, energy_distance_test_1d, median_heuristic_bandwidth_1d, mmd_test,
    mmd_test_1d, Kernel,
};

#[cfg(feature = "python")]
use crate::expressions::output_types::stats_output_dtype;
use crate::expressions::output_types::{f64_struct_output, generic_stats_output};

/// Public Rust-callable variant. Same input contract as the `pl_energy_distance` expression shim.
pub fn energy_distance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let n_perm = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[3].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    match energy_distance_test_1d(&x_vec, &y_vec, n_perm, seed) {
        Ok(result) => generic_stats_output(result.statistic, result.p_value, "energy_distance"),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "energy_distance"),
    }
}

/// Energy Distance test for comparing distributions.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_energy_distance(inputs: &[Series]) -> PolarsResult<Series> {
    energy_distance_fit(inputs)
}

/// Output dtype of `mmd_test`: struct{statistic: f64, p_value: f64, bandwidth: f64}.
/// `bandwidth` (the Gaussian kernel bandwidth actually used) was appended in 0.10.0.
#[cfg(feature = "python")]
fn mmd_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("bandwidth".into(), DataType::Float64),
    ];
    Ok(Field::new("mmd_test".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_mmd_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: n_permutations (u32,
/// default 999). `inputs[3]`: seed (u64, nullable). Optional trailing `inputs[4]`:
/// bandwidth (f64, nullable) of the Gaussian kernel `exp(-d^2 / (2 bandwidth^2))`;
/// absent or null selects the median heuristic (upstream
/// `Kernel::GaussianMedianHeuristic`: median absolute pairwise difference of the
/// pooled sample, floored at 0.01), which is the previous behaviour.
pub fn mmd_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let n_perm = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[3].u64()?.get(0);
    let bandwidth = match inputs.get(4) {
        Some(s) => super::inputs::as_f64(s)?.get(0),
        None => None,
    };

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let result = match bandwidth {
        // mmd_test_1d is mmd_test with Kernel::GaussianMedianHeuristic on 1-D rows.
        None => mmd_test_1d(&x_vec, &y_vec, n_perm, seed).and_then(|r| {
            median_heuristic_bandwidth_1d(&x_vec, &y_vec).map(|bw| (r.statistic, r.p_value, bw))
        }),
        Some(bw) => {
            let rows = |v: &[f64]| v.iter().map(|&a| vec![a]).collect::<Vec<_>>();
            if !(bw.is_finite() && bw > 0.0) {
                Err(anofox_statistics::StatError::InvalidParameter(
                    "bandwidth must be positive and finite".into(),
                ))
            } else {
                mmd_test(
                    &rows(&x_vec),
                    &rows(&y_vec),
                    Kernel::Gaussian { bandwidth: bw },
                    n_perm,
                    seed,
                )
                .map(|r| (r.statistic, r.p_value, bw))
            }
        }
    };
    let (stat, p, bw) = result.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    f64_struct_output(
        "mmd_test",
        &[("statistic", stat), ("p_value", p), ("bandwidth", bw)],
    )
}

/// Maximum Mean Discrepancy (MMD) test for comparing distributions, Gaussian
/// kernel with a fixed or median-heuristic bandwidth.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mmd_output_dtype)]
fn pl_mmd_test(inputs: &[Series]) -> PolarsResult<Series> {
    mmd_test_fit(inputs)
}

/// Multi-dimensional Energy Distance test for comparing multivariate distributions.
///
/// Input contract:
/// - inputs[0]: UInt32 scalar — d (number of feature dimensions)
/// - inputs[1]: UInt32 scalar — n_permutations
/// - inputs[2]: UInt64 scalar, nullable — seed
/// - inputs[3..3+d]: f64 Series — X sample, one Series per dimension
/// - inputs[3+d..3+2d]: f64 Series — Y sample, one Series per dimension
///
/// Each observation in X and Y is represented as a row across the d dimension columns.
pub fn energy_distance_nd_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let d = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(1) as usize;
    let n_perm = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[2].u64()?.get(0);

    // Collect X feature columns: inputs[3..3+d], each column is dimension j
    let mut x_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        if let Some(col_series) = inputs.get(3 + j) {
            let col: Vec<f64> = super::inputs::as_f64(col_series)?
                .into_no_null_iter()
                .collect();
            x_cols.push(col);
        }
    }

    // Collect Y feature columns: inputs[3+d..3+2d]
    let mut y_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        if let Some(col_series) = inputs.get(3 + d + j) {
            let col: Vec<f64> = super::inputs::as_f64(col_series)?
                .into_no_null_iter()
                .collect();
            y_cols.push(col);
        }
    }

    // Transpose column-major (dim × obs) to row-major (obs × dim) for the crate API
    let n_x = x_cols.first().map(|c| c.len()).unwrap_or(0);
    let x: Vec<Vec<f64>> = (0..n_x)
        .map(|obs| (0..x_cols.len()).map(|dim| x_cols[dim][obs]).collect())
        .collect();

    let n_y = y_cols.first().map(|c| c.len()).unwrap_or(0);
    let y: Vec<Vec<f64>> = (0..n_y)
        .map(|obs| (0..y_cols.len()).map(|dim| y_cols[dim][obs]).collect())
        .collect();

    match energy_distance_test(&x, &y, n_perm, seed) {
        Ok(result) => generic_stats_output(result.statistic, result.p_value, "energy_distance_nd"),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "energy_distance_nd"),
    }
}

/// Multi-dimensional Energy Distance test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_energy_distance_nd(inputs: &[Series]) -> PolarsResult<Series> {
    energy_distance_nd_fit(inputs)
}
