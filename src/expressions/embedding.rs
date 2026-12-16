//! Embedding drift between a reference and a current sample of vectors, wrapping
//! `anofox_statistics::drift` (crate 0.10.1, evidently's `embeddings_drift`):
//!
//! - `embedding_distance_drift`: a distance between the mean embeddings (euclidean,
//!   cosine, cityblock, chebyshev), against a fixed or a bootstrap threshold;
//! - `embedding_ratio_drift`: the share of components that drift under a per-component
//!   test (Wasserstein by default);
//! - `embedding_mmd_drift`: the squared MMD with a median-heuristic Gaussian kernel,
//!   against a fixed or a bootstrap threshold;
//! - `embedding_mmd_bandwidth`: that kernel's bandwidth.
//!
//! Each sample is a matrix given as `d` numeric columns or one `List(f64)` /
//! `Array(f64, d)` column (see [`matrix_rows`](super::monitoring::matrix_rows)); rows
//! with a missing or NaN value are dropped. Invalid data (an empty sample, rows of
//! different widths) gives a NaN score and a null decision, never an exception.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_statistics::drift::{
    embedding_distance_drift, embedding_mmd_bandwidth, embedding_mmd_drift, embedding_ratio_drift,
    DriftTest, EmbeddingDistance, EmbeddingThreshold,
};

use crate::expressions::monitoring::matrix_rows;
use crate::expressions::output_types::struct_output;

/// Options of the embedding drift expressions.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct EmbeddingKwargs {
    /// How many leading inputs form the reference matrix (the rest is the current one).
    pub n_reference_inputs: usize,
    /// `embedding_distance_drift`: `"euclidean"`, `"cosine"`, `"cityblock"`,
    /// `"chebyshev"`.
    pub metric: String,
    /// Fixed threshold (ignored when `bootstrap`).
    pub threshold: f64,
    /// Use a bootstrap threshold (a quantile of the statistic between two resamples of
    /// the reference).
    pub bootstrap: bool,
    /// Bootstrap resamples.
    pub n_bootstrap: usize,
    /// Bootstrap quantile.
    pub quantile: f64,
    /// Random seed for the bootstrap / permutation tests.
    pub seed: Option<u64>,
    /// `embedding_ratio_drift`: the per-component drift test (evidently's names).
    pub component_test: String,
    /// `embedding_ratio_drift`: the per-component threshold (`None` = the test's
    /// default).
    pub component_threshold: Option<f64>,
}

impl Default for EmbeddingKwargs {
    fn default() -> Self {
        Self {
            n_reference_inputs: 1,
            metric: "euclidean".into(),
            threshold: 0.2,
            bootstrap: false,
            n_bootstrap: 100,
            quantile: 0.95,
            seed: None,
            component_test: "wasserstein".into(),
            component_threshold: None,
        }
    }
}

impl EmbeddingKwargs {
    fn threshold(&self) -> EmbeddingThreshold {
        if self.bootstrap {
            EmbeddingThreshold::Bootstrap {
                n_bootstrap: self.n_bootstrap,
                quantile: self.quantile,
                seed: self.seed,
            }
        } else {
            EmbeddingThreshold::Fixed(self.threshold)
        }
    }

    fn check(&self) -> PolarsResult<()> {
        if self.bootstrap {
            if self.n_bootstrap == 0 {
                return Err(polars_err!(ComputeError: "n_bootstrap must be at least 1"));
            }
            if !(0.0..=1.0).contains(&self.quantile) {
                return Err(polars_err!(
                    ComputeError: "quantile must be in [0, 1], got {}", self.quantile
                ));
            }
        } else if !self.threshold.is_finite() {
            return Err(polars_err!(ComputeError: "threshold must be finite"));
        }
        Ok(())
    }
}

/// Rows of a matrix.
type Rows = Vec<Vec<f64>>;

/// Complete rows (no missing or NaN value) of a matrix.
fn complete_rows(cols: &[Series]) -> PolarsResult<Vec<Vec<f64>>> {
    Ok(matrix_rows(cols)?
        .into_iter()
        .flatten()
        .filter(|r| r.iter().all(|v| !v.is_nan()))
        .collect())
}

/// The reference and current matrices of an embedding drift call.
fn samples(inputs: &[Series], kwargs: &EmbeddingKwargs) -> PolarsResult<(Rows, Rows)> {
    let k = kwargs.n_reference_inputs;
    if k == 0 || k >= inputs.len() {
        return Err(polars_err!(
            ComputeError: "need reference and current inputs, got {} inputs with {} for the reference",
            inputs.len(),
            k
        ));
    }
    Ok((complete_rows(&inputs[..k])?, complete_rows(&inputs[k..])?))
}

#[cfg(feature = "python")]
fn embedding_drift_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("method".into(), DataType::String),
        Field::new("score".into(), DataType::Float64),
        Field::new("threshold".into(), DataType::Float64),
        Field::new("drifted".into(), DataType::Boolean),
    ];
    Ok(Field::new(
        "embedding_drift".into(),
        DataType::Struct(fields),
    ))
}

fn drift_output(
    method: &str,
    res: anofox_statistics::Result<anofox_statistics::drift::EmbeddingDriftResult>,
    fallback_threshold: f64,
) -> PolarsResult<Series> {
    let (score, threshold, drifted) = match res {
        Ok(r) => (r.score, r.threshold, Some(r.drifted)),
        Err(_) => (f64::NAN, fallback_threshold, None),
    };
    struct_output(
        "embedding_drift",
        &[
            Series::new("method".into(), [method]),
            Series::new("score".into(), [score]),
            Series::new("threshold".into(), [threshold]),
            Series::new("drifted".into(), [drifted]),
        ],
    )
}

fn parse_metric(name: &str) -> PolarsResult<EmbeddingDistance> {
    match name.to_lowercase().as_str() {
        "euclidean" => Ok(EmbeddingDistance::Euclidean),
        "cosine" => Ok(EmbeddingDistance::Cosine),
        "cityblock" | "manhattan" => Ok(EmbeddingDistance::Cityblock),
        "chebyshev" => Ok(EmbeddingDistance::Chebyshev),
        other => Err(polars_err!(
            ComputeError: "metric must be 'euclidean', 'cosine', 'cityblock' or 'chebyshev', got '{}'",
            other
        )),
    }
}

fn fallback(kwargs: &EmbeddingKwargs) -> f64 {
    if kwargs.bootstrap {
        f64::NAN
    } else {
        kwargs.threshold
    }
}

/// Public Rust-callable variant of the `pl_embedding_distance_drift` expression shim.
///
/// # Input contract (shared by the embedding drift `_fit` functions)
/// `inputs[..n_reference_inputs]`: the reference matrix, the rest the current matrix;
/// each is `d` numeric columns or one `List(f64)` / `Array(f64, d)` column. Rows with a
/// missing or NaN value are dropped. kwargs: see [`EmbeddingKwargs`].
///
/// Returns struct{method, score, threshold, drifted}: `method` is `"distance"`, the
/// score the distance between the two mean embeddings, `drifted` is `score >
/// threshold`. Invalid data gives a NaN score and a null decision.
///
/// # Errors
/// An unknown metric or invalid threshold options.
pub fn embedding_distance_drift_fit(
    inputs: &[Series],
    kwargs: &EmbeddingKwargs,
) -> PolarsResult<Series> {
    kwargs.check()?;
    let metric = parse_metric(&kwargs.metric)?;
    let (r, c) = samples(inputs, kwargs)?;
    let res = embedding_distance_drift(&r, &c, metric, kwargs.threshold());
    drift_output("distance", res, fallback(kwargs))
}

/// Embedding distance drift expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=embedding_drift_output_dtype)]
fn pl_embedding_distance_drift(inputs: &[Series], kwargs: EmbeddingKwargs) -> PolarsResult<Series> {
    embedding_distance_drift_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of the `pl_embedding_ratio_drift` expression shim (input
/// contract of [`embedding_distance_drift_fit`]).
///
/// Returns struct{method, score, threshold, drifted}: `method` is `"ratio"`, the score
/// the share of components whose `column_drift` test (`component_test`,
/// `component_threshold`) reports drift, `drifted` is `score > threshold`.
///
/// # Errors
/// An unknown component test or a non-finite threshold.
pub fn embedding_ratio_drift_fit(
    inputs: &[Series],
    kwargs: &EmbeddingKwargs,
) -> PolarsResult<Series> {
    if !kwargs.threshold.is_finite() {
        return Err(polars_err!(ComputeError: "threshold must be finite"));
    }
    let test = DriftTest::from_name(&kwargs.component_test).ok_or_else(
        || polars_err!(ComputeError: "unknown drift test '{}'", kwargs.component_test),
    )?;
    if kwargs.component_threshold.is_some_and(|t| !t.is_finite()) {
        return Err(polars_err!(ComputeError: "component_threshold must be finite"));
    }
    let (r, c) = samples(inputs, kwargs)?;
    let res = embedding_ratio_drift(
        &r,
        &c,
        test,
        kwargs.component_threshold,
        kwargs.threshold,
        kwargs.seed,
    );
    drift_output("ratio", res, kwargs.threshold)
}

/// Embedding ratio drift expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=embedding_drift_output_dtype)]
fn pl_embedding_ratio_drift(inputs: &[Series], kwargs: EmbeddingKwargs) -> PolarsResult<Series> {
    embedding_ratio_drift_fit(inputs, &kwargs)
}

/// Public Rust-callable variant of the `pl_embedding_mmd_drift` expression shim (input
/// contract of [`embedding_distance_drift_fit`]).
///
/// Returns struct{method, score, threshold, drifted}: `method` is `"mmd"`, the score the
/// squared MMD (Gaussian kernel, median heuristic; negative estimates reported as 0),
/// `drifted` is `MMD^2 > threshold`. Needs at least two rows per sample.
///
/// # Errors
/// Invalid threshold options.
pub fn embedding_mmd_drift_fit(
    inputs: &[Series],
    kwargs: &EmbeddingKwargs,
) -> PolarsResult<Series> {
    kwargs.check()?;
    let (r, c) = samples(inputs, kwargs)?;
    let res = embedding_mmd_drift(&r, &c, kwargs.threshold());
    drift_output("mmd", res, fallback(kwargs))
}

/// Embedding MMD drift expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=embedding_drift_output_dtype)]
fn pl_embedding_mmd_drift(inputs: &[Series], kwargs: EmbeddingKwargs) -> PolarsResult<Series> {
    embedding_mmd_drift_fit(inputs, &kwargs)
}

#[cfg(feature = "python")]
fn embedding_mmd_bandwidth_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "embedding_mmd_bandwidth".into(),
        DataType::Struct(vec![Field::new("bandwidth".into(), DataType::Float64)]),
    ))
}

/// Public Rust-callable variant of the `pl_embedding_mmd_bandwidth` expression shim
/// (input contract of [`embedding_distance_drift_fit`]; only `n_reference_inputs` is
/// read).
///
/// Returns struct{bandwidth}: the Gaussian kernel bandwidth `sqrt(median(d)^2 / 2)` of
/// `embedding_mmd_drift`, from the pairwise Euclidean distances between the reference
/// and the current rows (at most 1000 rows of each). Invalid data gives NaN.
pub fn embedding_mmd_bandwidth_fit(
    inputs: &[Series],
    kwargs: &EmbeddingKwargs,
) -> PolarsResult<Series> {
    let (r, c) = samples(inputs, kwargs)?;
    let b = embedding_mmd_bandwidth(&r, &c).unwrap_or(f64::NAN);
    struct_output(
        "embedding_mmd_bandwidth",
        &[Series::new("bandwidth".into(), [b])],
    )
}

/// Embedding MMD bandwidth expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=embedding_mmd_bandwidth_output_dtype)]
fn pl_embedding_mmd_bandwidth(inputs: &[Series], kwargs: EmbeddingKwargs) -> PolarsResult<Series> {
    embedding_mmd_bandwidth_fit(inputs, &kwargs)
}
