//! Modern statistical test expressions (Energy Distance, MMD, Wasserstein).

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    energy_distance_test, energy_distance_test_1d, median_heuristic_bandwidth,
    median_heuristic_bandwidth_1d, mmd_test, mmd_test_1d, wasserstein_distance_1d,
    wasserstein_test_1d, Kernel, StatError,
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

/// Output dtype of `mmd_test` and `mmd_test_nd`: struct{statistic: f64, p_value: f64,
/// bandwidth: f64}. `bandwidth` (the kernel bandwidth actually used; NaN for the
/// linear and polynomial kernels) was appended in 0.10.0.
#[cfg(feature = "python")]
fn mmd_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("bandwidth".into(), DataType::Float64),
    ];
    Ok(Field::new("mmd_test".into(), DataType::Struct(fields)))
}

/// Non-null values of a numeric input as f64.
fn non_null_f64(s: &Series) -> PolarsResult<Vec<f64>> {
    Ok(super::inputs::as_f64(s)?.iter().flatten().collect())
}

/// Optional scalar input at `idx` (absent or null gives `None`).
fn opt_f64(inputs: &[Series], idx: usize) -> PolarsResult<Option<f64>> {
    match inputs.get(idx) {
        Some(s) => Ok(super::inputs::as_f64(s)?.get(0)),
        None => Ok(None),
    }
}

/// MMD kernel options shared by `mmd_test_fit` and `mmd_test_nd_fit`.
struct MmdKernelSpec {
    /// "gaussian" (default), "laplacian", "linear" or "polynomial".
    kernel: String,
    /// Gaussian / Laplacian bandwidth; `None` selects the median heuristic.
    bandwidth: Option<f64>,
    degree: u32,
    scale: f64,
    offset: f64,
}

impl MmdKernelSpec {
    /// Read the kernel options from `inputs[bw_idx..]`: bandwidth (f64, nullable),
    /// kernel (String), degree (u32), scale (f64), offset (f64). Absent trailing
    /// inputs take the defaults (median-heuristic Gaussian; degree 2, scale 1,
    /// offset 1 for the polynomial kernel).
    fn from_inputs(inputs: &[Series], bw_idx: usize) -> PolarsResult<Self> {
        let kernel = match inputs.get(bw_idx + 1) {
            Some(s) => s.str()?.get(0).unwrap_or("gaussian").to_lowercase(),
            None => "gaussian".to_string(),
        };
        let degree = match inputs.get(bw_idx + 2) {
            Some(s) => super::inputs::as_u32(s)?.get(0).unwrap_or(2),
            None => 2,
        };
        Ok(Self {
            kernel,
            bandwidth: opt_f64(inputs, bw_idx)?,
            degree,
            scale: opt_f64(inputs, bw_idx + 3)?.unwrap_or(1.0),
            offset: opt_f64(inputs, bw_idx + 4)?.unwrap_or(1.0),
        })
    }

    /// Resolve to an upstream `Kernel` and the reported bandwidth (NaN for the
    /// bandwidth-free kernels). The median heuristic is upstream
    /// `median_heuristic_bandwidth` (median pairwise euclidean distance of the pooled
    /// rows, floored at 0.01).
    fn resolve(
        &self,
        x: &[Vec<f64>],
        y: &[Vec<f64>],
    ) -> PolarsResult<Result<(Kernel, f64), StatError>> {
        let bandwidth = || -> Result<f64, StatError> {
            match self.bandwidth {
                None => median_heuristic_bandwidth(x, y),
                Some(bw) if bw.is_finite() && bw > 0.0 => Ok(bw),
                Some(_) => Err(StatError::InvalidParameter(
                    "bandwidth must be positive and finite".into(),
                )),
            }
        };
        Ok(match self.kernel.as_str() {
            "gaussian" => bandwidth().map(|bw| (Kernel::Gaussian { bandwidth: bw }, bw)),
            "laplacian" => bandwidth().map(|bw| (Kernel::Laplacian { bandwidth: bw }, bw)),
            "linear" => Ok((Kernel::Linear, f64::NAN)),
            "polynomial" => Ok((
                Kernel::Polynomial {
                    degree: self.degree,
                    scale: self.scale,
                    offset: self.offset,
                },
                f64::NAN,
            )),
            other => polars_bail!(
                InvalidOperation: "mmd kernel must be 'gaussian', 'laplacian', 'linear' or \
                 'polynomial', got '{}'",
                other
            ),
        })
    }
}

/// Run the MMD permutation test on row-major samples; any upstream error gives NaN.
fn mmd_rows_output(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    spec: &MmdKernelSpec,
    n_perm: usize,
    seed: Option<u64>,
    name: &str,
) -> PolarsResult<Series> {
    let result = spec.resolve(x, y)?.and_then(|(kernel, bw)| {
        mmd_test(x, y, kernel, n_perm, seed).map(|r| (r.statistic, r.p_value, bw))
    });
    let (stat, p, bw) = result.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    f64_struct_output(
        name,
        &[("statistic", stat), ("p_value", p), ("bandwidth", bw)],
    )
}

/// Public Rust-callable variant. Same input contract as the `pl_mmd_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: n_permutations (u32,
/// default 999). `inputs[3]`: seed (u64, nullable). Optional trailing inputs (each
/// may be absent; absent or null takes the default):
/// - `inputs[4]`: bandwidth (f64, nullable) of the Gaussian kernel
///   `exp(-d^2 / (2 bandwidth^2))` or the Laplacian kernel `exp(-|d| / bandwidth)`;
///   null selects the median heuristic (median absolute pairwise difference of the
///   pooled sample, floored at 0.01).
/// - `inputs[5]`: kernel (String): `"gaussian"` (default), `"laplacian"`, `"linear"`
///   (`a * b`) or `"polynomial"` (`(scale * a * b + offset)^degree`). Added in 0.11.0.
/// - `inputs[6]`: degree (u32, default 2), `inputs[7]`: scale (f64, default 1),
///   `inputs[8]`: offset (f64, default 1) of the polynomial kernel.
///
/// The default (median-heuristic Gaussian) is upstream `mmd_test_1d`, the previous
/// behaviour. `bandwidth` in the output is NaN for the linear and polynomial kernels.
pub fn mmd_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x_vec = non_null_f64(&inputs[0])?;
    let y_vec = non_null_f64(&inputs[1])?;
    let n_perm = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[3].u64()?.get(0);
    let spec = MmdKernelSpec::from_inputs(inputs, 4)?;

    if spec.kernel == "gaussian" && spec.bandwidth.is_none() {
        // mmd_test_1d is mmd_test with Kernel::GaussianMedianHeuristic on 1-D rows.
        let result = mmd_test_1d(&x_vec, &y_vec, n_perm, seed).and_then(|r| {
            median_heuristic_bandwidth_1d(&x_vec, &y_vec).map(|bw| (r.statistic, r.p_value, bw))
        });
        let (stat, p, bw) = result.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
        return f64_struct_output(
            "mmd_test",
            &[("statistic", stat), ("p_value", p), ("bandwidth", bw)],
        );
    }
    let rows = |v: &[f64]| v.iter().map(|&a| vec![a]).collect::<Vec<_>>();
    mmd_rows_output(
        &rows(&x_vec),
        &rows(&y_vec),
        &spec,
        n_perm,
        seed,
        "mmd_test",
    )
}

/// Maximum Mean Discrepancy (MMD) test for comparing distributions, Gaussian,
/// Laplacian, linear or polynomial kernel.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mmd_output_dtype)]
fn pl_mmd_test(inputs: &[Series]) -> PolarsResult<Series> {
    mmd_test_fit(inputs)
}

/// Collect `d` dimension columns starting at `inputs[start]` and transpose them to
/// row-major observations (obs × dim). Columns are expected to be aligned (the Python
/// builder filters non-finite rows across all columns of a sample).
fn rows_from_columns(inputs: &[Series], start: usize, d: usize) -> PolarsResult<Vec<Vec<f64>>> {
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        if let Some(col_series) = inputs.get(start + j) {
            cols.push(non_null_f64(col_series)?);
        }
    }
    let n = cols.iter().map(|c| c.len()).min().unwrap_or(0);
    Ok((0..n)
        .map(|obs| cols.iter().map(|c| c[obs]).collect())
        .collect())
}

/// Public Rust-callable variant. Same input contract as the `pl_mmd_test_nd` expression shim.
///
/// Multivariate MMD permutation test (upstream `mmd_test` on d-dimensional rows).
///
/// # Input contract
/// - `inputs[0]`: UInt32 scalar — d (number of feature dimensions).
/// - `inputs[1]`: UInt32 scalar — n_permutations.
/// - `inputs[2]`: UInt64 scalar, nullable — seed.
/// - `inputs[3]`: f64 scalar, nullable — bandwidth (null: median heuristic, upstream
///   `median_heuristic_bandwidth`, the median euclidean distance between all pooled
///   rows, floored at 0.01).
/// - `inputs[4]`: String — kernel (`"gaussian"`, `"laplacian"`, `"linear"`,
///   `"polynomial"`); `inputs[5]`: u32 degree; `inputs[6]`: f64 scale;
///   `inputs[7]`: f64 offset.
/// - `inputs[8..8+d]`: f64 Series — X sample, one Series per dimension.
/// - `inputs[8+d..8+2d]`: f64 Series — Y sample, one Series per dimension.
///
/// Returns struct{statistic, p_value, bandwidth}; invalid input gives NaN.
pub fn mmd_test_nd_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let d = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(1) as usize;
    let n_perm = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[2].u64()?.get(0);
    let spec = MmdKernelSpec::from_inputs(inputs, 3)?;
    let x = rows_from_columns(inputs, 8, d)?;
    let y = rows_from_columns(inputs, 8 + d, d)?;
    mmd_rows_output(&x, &y, &spec, n_perm, seed, "mmd_test_nd")
}

/// Multivariate MMD test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mmd_output_dtype)]
fn pl_mmd_test_nd(inputs: &[Series]) -> PolarsResult<Series> {
    mmd_test_nd_fit(inputs)
}

/// Output dtype of `wasserstein_distance`: struct{distance: f64}.
#[cfg(feature = "python")]
fn wasserstein_distance_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "wasserstein_distance".into(),
        DataType::Struct(vec![Field::new("distance".into(), DataType::Float64)]),
    ))
}

/// Public Rust-callable variant. Same input contract as the `pl_wasserstein_distance`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: p (f64 scalar, >= 1,
/// default 1). Nulls are dropped.
///
/// Returns struct{distance}: the p-Wasserstein distance between the two empirical
/// distributions (upstream `wasserstein_distance_1d`, R
/// `transport::wasserstein1d(x, y, p)`). Invalid input (empty sample, non-finite
/// value, p < 1) gives NaN.
pub fn wasserstein_distance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = non_null_f64(&inputs[0])?;
    let y = non_null_f64(&inputs[1])?;
    let p = opt_f64(inputs, 2)?.unwrap_or(1.0);
    let distance = wasserstein_distance_1d(&x, &y, p).unwrap_or(f64::NAN);
    f64_struct_output("wasserstein_distance", &[("distance", distance)])
}

/// p-Wasserstein distance between two samples.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=wasserstein_distance_output_dtype)]
fn pl_wasserstein_distance(inputs: &[Series]) -> PolarsResult<Series> {
    wasserstein_distance_fit(inputs)
}

/// Output dtype of `wasserstein_test`: struct{distance, distance_normed, p_value}.
#[cfg(feature = "python")]
fn wasserstein_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("distance".into(), DataType::Float64),
        Field::new("distance_normed".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new(
        "wasserstein_test".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant. Same input contract as the `pl_wasserstein_test`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: reference sample x (f64). `inputs[1]`: current sample y (f64).
/// `inputs[2]`: p (f64 scalar, >= 1, default 1). `inputs[3]`: n_permutations (u32,
/// default 999; 0 skips the test). `inputs[4]`: seed (u64, nullable). Nulls are dropped.
///
/// Returns struct{distance, distance_normed, p_value} from upstream
/// `wasserstein_test_1d`: `distance_normed` is `distance / max(sd(x), 0.001)` with the
/// population SD of the reference sample (evidently's normed Wasserstein drift score),
/// `p_value` the permutation p-value `(1 + #{W_p* >= W_p}) / (1 + n_permutations)`
/// (NaN when `n_permutations` is 0). Invalid input gives NaN.
pub fn wasserstein_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = non_null_f64(&inputs[0])?;
    let y = non_null_f64(&inputs[1])?;
    let p = opt_f64(inputs, 2)?.unwrap_or(1.0);
    let n_perm = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[4].u64()?.get(0);
    let nan = f64::NAN;
    let (distance, normed, p_value) = match wasserstein_test_1d(&x, &y, p, n_perm, seed) {
        Ok(r) => (r.distance, r.distance_normed, r.p_value.unwrap_or(nan)),
        Err(_) => (nan, nan, nan),
    };
    f64_struct_output(
        "wasserstein_test",
        &[
            ("distance", distance),
            ("distance_normed", normed),
            ("p_value", p_value),
        ],
    )
}

/// p-Wasserstein two-sample permutation test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=wasserstein_test_output_dtype)]
fn pl_wasserstein_test(inputs: &[Series]) -> PolarsResult<Series> {
    wasserstein_test_fit(inputs)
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
