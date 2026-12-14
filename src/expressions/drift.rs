//! Univariate data drift between a reference and a current sample, wrapping
//! `anofox_statistics::drift` (crate 0.10.1, evidently's `stattests`):
//!
//! - binned divergences: `psi`, `kl_divergence`, `jensen_shannon`, `hellinger` (numeric
//!   samples on common bins, label samples per category, or pre-binned proportions);
//! - the common bins themselves: `binned_proportions`;
//! - drift tests on categories: `tvd_test` (permutation p-value), `drift_z_test`
//!   (R `prop.test`), `chisq_drift` / `g_drift` (goodness of fit against the reference);
//! - the per-column dispatcher `column_drift` (18 evidently tests, evidently's automatic
//!   test choice) and the dataset rule `dataset_drift`;
//! - the 1-d helpers `energy_distance_1d` and `empirical_mmd_bandwidth`.
//!
//! Samples arrive as two columns of any length (the Python wrapper filters a long-form
//! column by an `is_reference` mask). A String column is read as category labels, any
//! numeric or boolean column as numbers; nulls (and, for numbers, NaN) are dropped.
//! Data that leaves a measure undefined (an empty sample, an infinite value) gives NaN
//! or null, never an exception, so one bad group does not fail a `group_by`.

use std::collections::BTreeSet;

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::drift::{
    binned_proportions, category_proportions, chisq_drift, chisq_drift_numeric,
    column_drift_categorical, column_drift_numeric, dataset_drift, empirical_mmd_bandwidth,
    energy_distance_1d, g_drift, g_drift_numeric, hellinger, hellinger_categorical,
    hellinger_from_proportions, jensen_shannon, jensen_shannon_categorical,
    jensen_shannon_divergence_from_proportions, kl_divergence, kl_divergence_categorical,
    kl_divergence_from_proportions, psi, psi_categorical, psi_from_proportions, tvd_test,
    tvd_test_numeric, z_test, z_test_numeric, Binning, DivergenceResult, DriftOptions, DriftTest,
    ZeroFill,
};
use anofox_statistics::{Alternative, ChiSquareResult};

use crate::expressions::output_types::{list_f64_field, struct_output};

// =============================================================================
// Shared input helpers
// =============================================================================

/// A reference and a current sample, read as numbers or as category labels.
enum Pair {
    Num(Vec<f64>, Vec<f64>),
    Cat(Vec<String>, Vec<String>),
}

impl Pair {
    fn lens(&self) -> (usize, usize) {
        match self {
            Pair::Num(r, c) => (r.len(), c.len()),
            Pair::Cat(r, c) => (r.len(), c.len()),
        }
    }
}

fn opt_str(inputs: &[Series], idx: usize) -> PolarsResult<Option<String>> {
    match inputs.get(idx) {
        Some(s) if s.null_count() < s.len() => Ok(s.str()?.get(0).map(str::to_string)),
        _ => Ok(None),
    }
}

fn opt_f64(inputs: &[Series], idx: usize) -> PolarsResult<Option<f64>> {
    match inputs.get(idx) {
        Some(s) if !s.is_empty() => Ok(super::inputs::as_f64(s)?.get(0)),
        _ => Ok(None),
    }
}

fn opt_u32(inputs: &[Series], idx: usize) -> PolarsResult<Option<u32>> {
    match inputs.get(idx) {
        Some(s) if !s.is_empty() => Ok(super::inputs::as_u32(s)?.get(0)),
        _ => Ok(None),
    }
}

fn opt_u64(inputs: &[Series], idx: usize) -> PolarsResult<Option<u64>> {
    match inputs.get(idx) {
        Some(s) if s.null_count() < s.len() => Ok(s.cast(&DataType::UInt64)?.u64()?.get(0)),
        _ => Ok(None),
    }
}

fn opt_bool(inputs: &[Series], idx: usize) -> PolarsResult<Option<bool>> {
    match inputs.get(idx) {
        Some(s) if s.null_count() < s.len() => Ok(s.cast(&DataType::Boolean)?.bool()?.get(0)),
        _ => Ok(None),
    }
}

fn labels(s: &Series) -> PolarsResult<Vec<String>> {
    let s = s.cast(&DataType::String)?;
    Ok(s.str()?.iter().flatten().map(str::to_string).collect())
}

fn numbers(s: &Series) -> PolarsResult<Vec<f64>> {
    Ok(super::inputs::as_f64(s)?
        .iter()
        .flatten()
        .filter(|v| !v.is_nan())
        .collect())
}

/// Read the two samples. `categorical`: `Some(true)` reads labels (any dtype cast to
/// String), `Some(false)` numbers, `None` labels when either column is a String column.
fn read_pair(
    reference: &Series,
    current: &Series,
    categorical: Option<bool>,
) -> PolarsResult<Pair> {
    let cat = categorical.unwrap_or_else(|| {
        matches!(reference.dtype(), DataType::String) || matches!(current.dtype(), DataType::String)
    });
    Ok(if cat {
        Pair::Cat(labels(reference)?, labels(current)?)
    } else {
        Pair::Num(numbers(reference)?, numbers(current)?)
    })
}

/// `"auto"` (default), `"sturges"`, `"quantile"` (with `n_bins`, default 10) or
/// `"categorical"`.
fn parse_binning(name: Option<&str>, n_bins: Option<u32>) -> PolarsResult<Binning> {
    match name.unwrap_or("auto") {
        "auto" => Ok(Binning::Auto),
        "sturges" => Ok(Binning::Sturges),
        "quantile" => Ok(Binning::Quantile(n_bins.unwrap_or(10) as usize)),
        "categorical" => Ok(Binning::Categorical),
        other => Err(polars_err!(
            ComputeError: "binning must be 'auto', 'sturges', 'quantile' or 'categorical', got '{}'",
            other
        )),
    }
}

/// A null fill is evidently's rule, a number a constant fill.
fn parse_zero_fill(fill: Option<f64>) -> ZeroFill {
    match fill {
        None => ZeroFill::Evidently,
        Some(eps) => ZeroFill::Constant(eps),
    }
}

fn parse_alternative(s: Option<&str>) -> Alternative {
    match s.map(str::to_lowercase).as_deref() {
        Some("less") => Alternative::Less,
        Some("greater") => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

fn u32_field(name: &str, v: Option<usize>) -> Series {
    Series::new(name.into(), [v.map(|x| x as u32)])
}

fn f64_field(name: &str, v: f64) -> Series {
    Series::new(name.into(), [v])
}

fn list_str_field(name: &str, v: &[String]) -> Series {
    let inner = if v.is_empty() {
        Series::new_empty("".into(), &DataType::String)
    } else {
        Series::new("".into(), v)
    };
    Series::new(name.into(), [inner])
}

/// A number as a category label: `1` for `1.0`, `0` for `-0.0`.
fn num_label(v: f64) -> String {
    format!("{}", if v == 0.0 { 0.0 } else { v })
}

/// Sorted distinct categories of both samples (the order of the upstream counts).
fn categories(pair: &Pair) -> Vec<String> {
    match pair {
        Pair::Cat(r, c) => r
            .iter()
            .chain(c)
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        Pair::Num(r, c) => {
            let mut v: Vec<f64> = r
                .iter()
                .chain(c)
                .map(|&x| if x == 0.0 { 0.0 } else { x })
                .collect();
            v.sort_unstable_by(|a, b| a.total_cmp(b));
            v.dedup();
            v.into_iter().map(num_label).collect()
        }
    }
}

// =============================================================================
// Binned divergences: psi, kl_divergence, jensen_shannon, hellinger
// =============================================================================

#[derive(Clone, Copy)]
enum Measure {
    Psi,
    Kl,
    Js,
    Hellinger,
}

#[cfg(feature = "python")]
fn divergence_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("divergence".into(), DataType::Float64),
        Field::new("n_bins".into(), DataType::UInt32),
        Field::new("n_reference".into(), DataType::UInt32),
        Field::new("n_current".into(), DataType::UInt32),
    ];
    Ok(Field::new("divergence".into(), DataType::Struct(fields)))
}

fn divergence_series(
    statistic: f64,
    divergence: Option<f64>,
    n_bins: Option<usize>,
    n_reference: Option<usize>,
    n_current: Option<usize>,
) -> PolarsResult<Series> {
    struct_output(
        "divergence",
        &[
            f64_field("statistic", statistic),
            f64_field("divergence", divergence.unwrap_or(f64::NAN)),
            u32_field("n_bins", n_bins),
            u32_field("n_reference", n_reference),
            u32_field("n_current", n_current),
        ],
    )
}

fn divergence_fit(measure: Measure, inputs: &[Series]) -> PolarsResult<Series> {
    let binning = parse_binning(opt_str(inputs, 2)?.as_deref(), opt_u32(inputs, 3)?)?;
    let fill = parse_zero_fill(opt_f64(inputs, 4)?);
    let base = opt_f64(inputs, 5)?;
    let categorical = opt_bool(inputs, 6)?;
    let proportions = opt_bool(inputs, 7)?.unwrap_or(false);

    if proportions {
        let p = super::inputs::as_f64(&inputs[0])?;
        let q = super::inputs::as_f64(&inputs[1])?;
        let (p, q): (Option<Vec<f64>>, Option<Vec<f64>>) = (
            p.iter().collect::<Option<Vec<_>>>(),
            q.iter().collect::<Option<Vec<_>>>(),
        );
        let (Some(p), Some(q)) = (p, q) else {
            return divergence_series(f64::NAN, None, None, None, None);
        };
        let k = Some(p.len()).filter(|_| p.len() == q.len());
        let (stat, div) = match measure {
            Measure::Psi => (psi_from_proportions(&p, &q, fill).ok(), None),
            Measure::Kl => (
                kl_divergence_from_proportions(&p, &q, base, fill).ok(),
                None,
            ),
            Measure::Hellinger => (hellinger_from_proportions(&p, &q).ok(), None),
            Measure::Js => {
                let d = jensen_shannon_divergence_from_proportions(&p, &q, base).ok();
                (d.map(f64::sqrt), d)
            }
        };
        return divergence_series(stat.unwrap_or(f64::NAN), div, k, None, None);
    }

    let pair = read_pair(&inputs[0], &inputs[1], categorical)?;
    let (nr, nc) = pair.lens();
    let res: Option<DivergenceResult> = match (&pair, measure) {
        (Pair::Num(r, c), Measure::Psi) => psi(r, c, binning, fill).ok(),
        (Pair::Num(r, c), Measure::Kl) => kl_divergence(r, c, binning, base, fill).ok(),
        (Pair::Num(r, c), Measure::Js) => jensen_shannon(r, c, binning, base).ok(),
        (Pair::Num(r, c), Measure::Hellinger) => hellinger(r, c, binning).ok(),
        (Pair::Cat(r, c), Measure::Psi) => psi_categorical(r, c, fill).ok(),
        (Pair::Cat(r, c), Measure::Kl) => kl_divergence_categorical(r, c, base, fill).ok(),
        (Pair::Cat(r, c), Measure::Js) => jensen_shannon_categorical(r, c, base).ok(),
        (Pair::Cat(r, c), Measure::Hellinger) => hellinger_categorical(r, c).ok(),
    };
    match res {
        Some(r) => divergence_series(
            r.statistic,
            r.divergence,
            Some(r.n_bins),
            Some(r.n_reference),
            Some(r.n_current),
        ),
        None => divergence_series(f64::NAN, None, None, Some(nr), Some(nc)),
    }
}

/// Public Rust-callable variant of the `pl_psi` expression shim.
///
/// # Input contract (shared by `psi_fit`, `kl_divergence_fit`, `jensen_shannon_fit`,
/// `hellinger_fit`)
/// `inputs[0]`: reference sample, `inputs[1]`: current sample (numeric, boolean or
/// String; nulls and NaN dropped). `inputs[2]`: binning (str: `"auto"`, `"sturges"`,
/// `"quantile"`, `"categorical"`; default auto). `inputs[3]`: n_bins (u32, quantile
/// binning, default 10). `inputs[4]`: zero fill (f64, nullable: null = evidently's rule;
/// psi / kl only). `inputs[5]`: log base (f64, nullable = e; kl / js only).
/// `inputs[6]`: categorical (bool, nullable: null = String columns are labels).
/// `inputs[7]`: proportions (bool: the inputs are pre-binned proportions `p`, `q` of
/// equal length). Trailing inputs may be omitted.
///
/// Returns struct{statistic, divergence, n_bins, n_reference, n_current}:
/// `divergence` is the Jensen-Shannon divergence (`statistic^2`) for `jensen_shannon`
/// and NaN otherwise. Invalid data gives a NaN statistic.
///
/// # Errors
/// An unknown binning name.
pub fn psi_fit(inputs: &[Series]) -> PolarsResult<Series> {
    divergence_fit(Measure::Psi, inputs)
}

/// Population stability index expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=divergence_output_dtype)]
fn pl_psi(inputs: &[Series]) -> PolarsResult<Series> {
    psi_fit(inputs)
}

/// Public Rust-callable variant of the `pl_kl_divergence` expression shim. Input
/// contract as [`psi_fit`].
pub fn kl_divergence_fit(inputs: &[Series]) -> PolarsResult<Series> {
    divergence_fit(Measure::Kl, inputs)
}

/// Kullback-Leibler divergence expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=divergence_output_dtype)]
fn pl_kl_divergence(inputs: &[Series]) -> PolarsResult<Series> {
    kl_divergence_fit(inputs)
}

/// Public Rust-callable variant of the `pl_jensen_shannon` expression shim. Input
/// contract as [`psi_fit`].
pub fn jensen_shannon_fit(inputs: &[Series]) -> PolarsResult<Series> {
    divergence_fit(Measure::Js, inputs)
}

/// Jensen-Shannon distance expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=divergence_output_dtype)]
fn pl_jensen_shannon(inputs: &[Series]) -> PolarsResult<Series> {
    jensen_shannon_fit(inputs)
}

/// Public Rust-callable variant of the `pl_hellinger` expression shim. Input contract
/// as [`psi_fit`].
pub fn hellinger_fit(inputs: &[Series]) -> PolarsResult<Series> {
    divergence_fit(Measure::Hellinger, inputs)
}

/// Hellinger distance expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=divergence_output_dtype)]
fn pl_hellinger(inputs: &[Series]) -> PolarsResult<Series> {
    hellinger_fit(inputs)
}

// =============================================================================
// binned_proportions
// =============================================================================

#[cfg(feature = "python")]
fn binned_proportions_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("labels".into(), DataType::List(Box::new(DataType::String))),
        Field::new(
            "reference".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "current".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new(
        "binned_proportions".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant of the `pl_binned_proportions` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference, `inputs[1]`: current (as [`psi_fit`]). `inputs[2]`: binning
/// (str). `inputs[3]`: n_bins (u32). `inputs[4]`: categorical (bool, nullable).
///
/// Returns struct{labels, reference, current}: the proportions of each sample per bin
/// (parallel lists, no zero fill). `labels` holds the categories (sorted) when the bins
/// are categories (label input, `"categorical"` binning, or `"auto"` resolving to one
/// bin per value) and is empty for histogram bins. Invalid data gives empty lists.
///
/// # Errors
/// An unknown binning name.
pub fn binned_proportions_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let binning = parse_binning(opt_str(inputs, 2)?.as_deref(), opt_u32(inputs, 3)?)?;
    let categorical = opt_bool(inputs, 4)?;
    let pair = read_pair(&inputs[0], &inputs[1], categorical)?;
    let res = match &pair {
        Pair::Num(r, c) => binned_proportions(r, c, binning).ok(),
        Pair::Cat(r, c) => category_proportions(r, c).ok(),
    };
    let (p, q) = res.unwrap_or_default();
    let per_value = match (&pair, binning) {
        (Pair::Cat(..), _) | (_, Binning::Categorical) => true,
        (Pair::Num(r, _), Binning::Auto) => {
            let mut v = r.clone();
            v.sort_unstable_by(|a, b| a.total_cmp(b));
            v.dedup();
            v.len() <= 20
        }
        _ => false,
    };
    let labels = if per_value && !p.is_empty() {
        categories(&pair)
    } else {
        Vec::new()
    };
    struct_output(
        "binned_proportions",
        &[
            list_str_field("labels", &labels),
            list_f64_field("reference", &p),
            list_f64_field("current", &q),
        ],
    )
}

/// Common bins of a reference and a current sample expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=binned_proportions_output_dtype)]
fn pl_binned_proportions(inputs: &[Series]) -> PolarsResult<Series> {
    binned_proportions_fit(inputs)
}

// =============================================================================
// tvd_test
// =============================================================================

#[cfg(feature = "python")]
fn tvd_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("n_categories".into(), DataType::UInt32),
        Field::new("n_permutations".into(), DataType::UInt32),
        Field::new("n_reference".into(), DataType::UInt32),
        Field::new("n_current".into(), DataType::UInt32),
    ];
    Ok(Field::new("tvd_test".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of the `pl_tvd_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference, `inputs[1]`: current (as [`psi_fit`]; numbers are compared
/// as categories). `inputs[2]`: n_permutations (u32, default 1000). `inputs[3]`: seed
/// (u64, nullable). `inputs[4]`: categorical (bool, nullable).
///
/// Returns struct{statistic, p_value, n_categories, n_permutations, n_reference,
/// n_current}: the total variation distance `0.5 * sum|p - q|` and the permutation
/// p-value `(1 + #{TVD* >= TVD}) / (1 + n_permutations)`. Invalid data gives NaN.
pub fn tvd_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let n_perm = opt_u32(inputs, 2)?.unwrap_or(1000) as usize;
    let seed = opt_u64(inputs, 3)?;
    let pair = read_pair(&inputs[0], &inputs[1], opt_bool(inputs, 4)?)?;
    let (nr, nc) = pair.lens();
    let res = match &pair {
        Pair::Num(r, c) => tvd_test_numeric(r, c, n_perm, seed),
        Pair::Cat(r, c) => tvd_test(r, c, n_perm, seed),
    }
    .ok();
    let fields = match res {
        Some(r) => [
            f64_field("statistic", r.statistic),
            f64_field("p_value", r.p_value),
            u32_field("n_categories", Some(r.n_categories)),
            u32_field("n_permutations", Some(r.n_permutations)),
            u32_field("n_reference", Some(r.n_reference)),
            u32_field("n_current", Some(r.n_current)),
        ],
        None => [
            f64_field("statistic", f64::NAN),
            f64_field("p_value", f64::NAN),
            u32_field("n_categories", None),
            u32_field("n_permutations", Some(n_perm)),
            u32_field("n_reference", Some(nr)),
            u32_field("n_current", Some(nc)),
        ],
    };
    struct_output("tvd_test", &fields)
}

/// Total variation distance permutation test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=tvd_test_output_dtype)]
fn pl_tvd_test(inputs: &[Series]) -> PolarsResult<Series> {
    tvd_test_fit(inputs)
}

// =============================================================================
// drift_z_test
// =============================================================================

#[cfg(feature = "python")]
fn drift_z_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("estimate_reference".into(), DataType::Float64),
        Field::new("estimate_current".into(), DataType::Float64),
        Field::new("n_categories".into(), DataType::UInt32),
        Field::new("n_reference".into(), DataType::UInt32),
        Field::new("n_current".into(), DataType::UInt32),
    ];
    Ok(Field::new("drift_z_test".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of the `pl_drift_z_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference, `inputs[1]`: current (as [`psi_fit`]; numbers are compared
/// as categories). `inputs[2]`: alternative (str: `"two-sided"`, `"less"`,
/// `"greater"`). `inputs[3]`: categorical (bool, nullable).
///
/// Returns struct{statistic, p_value, estimate_reference, estimate_current,
/// n_categories, n_reference, n_current}: the two-proportion z test of the share of
/// values other than the smallest category (R `prop.test(correct = FALSE)`; the
/// two-sided p-value is that of `X^2 = z^2`). Invalid data gives NaN.
pub fn drift_z_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let alternative = parse_alternative(opt_str(inputs, 2)?.as_deref());
    let pair = read_pair(&inputs[0], &inputs[1], opt_bool(inputs, 3)?)?;
    let (nr, nc) = pair.lens();
    let res = match &pair {
        Pair::Num(r, c) => z_test_numeric(r, c, alternative),
        Pair::Cat(r, c) => z_test(r, c, alternative),
    }
    .ok();
    let fields = match res {
        Some(r) => [
            f64_field("statistic", r.statistic),
            f64_field("p_value", r.p_value),
            f64_field("estimate_reference", r.estimate[0]),
            f64_field("estimate_current", r.estimate[1]),
            u32_field("n_categories", Some(r.n_categories)),
            u32_field("n_reference", Some(r.n_reference)),
            u32_field("n_current", Some(r.n_current)),
        ],
        None => [
            f64_field("statistic", f64::NAN),
            f64_field("p_value", f64::NAN),
            f64_field("estimate_reference", f64::NAN),
            f64_field("estimate_current", f64::NAN),
            u32_field("n_categories", None),
            u32_field("n_reference", Some(nr)),
            u32_field("n_current", Some(nc)),
        ],
    };
    struct_output("drift_z_test", &fields)
}

/// Two-proportion z drift test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=drift_z_test_output_dtype)]
fn pl_drift_z_test(inputs: &[Series]) -> PolarsResult<Series> {
    drift_z_test_fit(inputs)
}

// =============================================================================
// chisq_drift / g_drift
// =============================================================================

#[cfg(feature = "python")]
fn gof_drift_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new(
            "categories".into(),
            DataType::List(Box::new(DataType::String)),
        ),
        Field::new(
            "expected".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "residuals".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("gof_drift".into(), DataType::Struct(fields)))
}

fn gof_fit(inputs: &[Series], g: bool) -> PolarsResult<Series> {
    let pair = read_pair(&inputs[0], &inputs[1], opt_bool(inputs, 2)?)?;
    let res: Option<ChiSquareResult> = match (&pair, g) {
        (Pair::Num(r, c), false) => chisq_drift_numeric(r, c).ok(),
        (Pair::Num(r, c), true) => g_drift_numeric(r, c).ok(),
        (Pair::Cat(r, c), false) => chisq_drift(r, c).ok(),
        (Pair::Cat(r, c), true) => g_drift(r, c).ok(),
    };
    let fields = match res {
        Some(r) => {
            let expected = r.expected.into_iter().next().unwrap_or_default();
            let residuals = r
                .residuals
                .and_then(|v| v.into_iter().next())
                .unwrap_or_default();
            [
                f64_field("statistic", r.statistic),
                f64_field("df", r.df),
                f64_field("p_value", r.p_value),
                list_str_field("categories", &categories(&pair)),
                list_f64_field("expected", &expected),
                list_f64_field("residuals", &residuals),
            ]
        }
        None => [
            f64_field("statistic", f64::NAN),
            f64_field("df", f64::NAN),
            f64_field("p_value", f64::NAN),
            list_str_field("categories", &[]),
            list_f64_field("expected", &[]),
            list_f64_field("residuals", &[]),
        ],
    };
    struct_output("gof_drift", &fields)
}

/// Public Rust-callable variant of the `pl_chisq_drift` expression shim.
///
/// # Input contract (shared with `g_drift_fit`)
/// `inputs[0]`: reference, `inputs[1]`: current (as [`psi_fit`]; numbers are compared
/// as categories). `inputs[2]`: categorical (bool, nullable).
///
/// Returns struct{statistic, df, p_value, categories, expected, residuals}: Pearson's
/// goodness-of-fit test of the current category counts against the reference
/// proportions (`expected = reference counts * n_current / n_reference`, scipy
/// `chisquare`); a category absent from the reference gives an infinite statistic and
/// p-value 0. `categories` are sorted (numerically for numbers). Invalid data gives NaN.
pub fn chisq_drift_fit(inputs: &[Series]) -> PolarsResult<Series> {
    gof_fit(inputs, false)
}

/// Chi-squared goodness-of-fit drift test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=gof_drift_output_dtype)]
fn pl_chisq_drift(inputs: &[Series]) -> PolarsResult<Series> {
    chisq_drift_fit(inputs)
}

/// Public Rust-callable variant of the `pl_g_drift` expression shim: the
/// log-likelihood-ratio (G) form of [`chisq_drift_fit`], same contract.
pub fn g_drift_fit(inputs: &[Series]) -> PolarsResult<Series> {
    gof_fit(inputs, true)
}

/// G goodness-of-fit drift test expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=gof_drift_output_dtype)]
fn pl_g_drift(inputs: &[Series]) -> PolarsResult<Series> {
    g_drift_fit(inputs)
}

// =============================================================================
// column_drift
// =============================================================================

#[cfg(feature = "python")]
fn column_drift_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("test".into(), DataType::String),
        Field::new("score".into(), DataType::Float64),
        Field::new("threshold".into(), DataType::Float64),
        Field::new("drifted".into(), DataType::Boolean),
    ];
    Ok(Field::new("column_drift".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of the `pl_column_drift` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference, `inputs[1]`: current (as [`psi_fit`]). `inputs[2]`: test
/// (str, nullable: one of evidently's 18 names, null = evidently's automatic choice).
/// `inputs[3]`: threshold (f64, nullable = the test's default). `inputs[4]`: binning
/// (str). `inputs[5]`: n_bins (u32). `inputs[6]`: zero fill (f64, nullable).
/// `inputs[7]`: n_permutations (u32, default 1000). `inputs[8]`: seed (u64, nullable).
/// `inputs[9]`: categorical (bool, nullable).
///
/// Returns struct{test, score, threshold, drifted}: the test used, its score (a p-value
/// or a distance), the threshold and evidently's drift decision. Invalid data gives a
/// NaN score and a null decision.
///
/// # Errors
/// An unknown test or binning name, a non-finite threshold, or a numeric-only test on a
/// label column.
pub fn column_drift_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let test = match opt_str(inputs, 2)? {
        None => None,
        Some(name) => Some(
            DriftTest::from_name(&name)
                .ok_or_else(|| polars_err!(ComputeError: "unknown drift test '{}'", name))?,
        ),
    };
    let threshold = opt_f64(inputs, 3)?;
    if threshold.is_some_and(|t| !t.is_finite()) {
        return Err(polars_err!(ComputeError: "threshold must be finite"));
    }
    let options = DriftOptions {
        test,
        threshold,
        binning: parse_binning(opt_str(inputs, 4)?.as_deref(), opt_u32(inputs, 5)?)?,
        zero_fill: parse_zero_fill(opt_f64(inputs, 6)?),
        n_permutations: opt_u32(inputs, 7)?.unwrap_or(1000) as usize,
        seed: opt_u64(inputs, 8)?,
    };
    let pair = read_pair(&inputs[0], &inputs[1], opt_bool(inputs, 9)?)?;
    if let (Pair::Cat(..), Some(t)) = (&pair, test) {
        if !t.supports_categorical() {
            return Err(polars_err!(
                ComputeError: "drift test '{}' does not apply to label columns", t.name()
            ));
        }
    }
    let res = match &pair {
        Pair::Num(r, c) => column_drift_numeric(r, c, &options),
        Pair::Cat(r, c) => column_drift_categorical(r, c, &options),
    };
    let (name, score, thr, drifted) = match res {
        Ok(r) => (Some(r.test), r.score, r.threshold, Some(r.drifted)),
        Err(_) => {
            let chosen = test.or_else(|| match &pair {
                Pair::Num(r, c) if !r.is_empty() && !c.is_empty() => {
                    Some(anofox_statistics::drift::default_drift_test_numeric(r, c))
                }
                Pair::Cat(r, c) if !r.is_empty() && !c.is_empty() => Some(
                    anofox_statistics::drift::default_drift_test_categorical(r, c),
                ),
                _ => None,
            });
            let thr = threshold
                .or(chosen.map(|t| t.default_threshold()))
                .unwrap_or(f64::NAN);
            (chosen, f64::NAN, thr, None)
        }
    };
    struct_output(
        "column_drift",
        &[
            Series::new("test".into(), [name.map(|t| t.name())]),
            f64_field("score", score),
            f64_field("threshold", thr),
            Series::new("drifted".into(), [drifted]),
        ],
    )
}

/// Per-column drift decision expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=column_drift_output_dtype)]
fn pl_column_drift(inputs: &[Series]) -> PolarsResult<Series> {
    column_drift_fit(inputs)
}

// =============================================================================
// dataset_drift
// =============================================================================

#[cfg(feature = "python")]
fn dataset_drift_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("n_columns".into(), DataType::UInt32),
        Field::new("n_drifted".into(), DataType::UInt32),
        Field::new("share_drifted".into(), DataType::Float64),
        Field::new("dataset_drift".into(), DataType::Boolean),
    ];
    Ok(Field::new("dataset_drift".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of the `pl_dataset_drift` expression shim.
///
/// # Input contract
/// `inputs[0]`: per-column drift decisions (bool, or 0/1 numbers; nulls dropped).
/// `inputs[1]`: drift_share (f64 in [0, 1], default 0.5).
///
/// Returns struct{n_columns, n_drifted, share_drifted, dataset_drift}: the dataset
/// drifts when `share_drifted >= drift_share` (evidently's `DatasetDriftMetric`). No
/// decisions give a NaN share and a null decision.
///
/// # Errors
/// `drift_share` outside [0, 1].
pub fn dataset_drift_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let share = opt_f64(inputs, 1)?.unwrap_or(0.5);
    if !(0.0..=1.0).contains(&share) {
        return Err(polars_err!(ComputeError: "drift_share must be in [0, 1], got {}", share));
    }
    let drifted: Vec<bool> = inputs[0]
        .cast(&DataType::Boolean)?
        .bool()?
        .iter()
        .flatten()
        .collect();
    let fields = match dataset_drift(&drifted, share) {
        Ok(d) => [
            u32_field("n_columns", Some(d.n_columns)),
            u32_field("n_drifted", Some(d.n_drifted)),
            f64_field("share_drifted", d.share_drifted),
            Series::new("dataset_drift".into(), [Some(d.dataset_drift)]),
        ],
        Err(_) => [
            u32_field("n_columns", Some(0)),
            u32_field("n_drifted", Some(0)),
            f64_field("share_drifted", f64::NAN),
            Series::new("dataset_drift".into(), [None::<bool>]),
        ],
    };
    struct_output("dataset_drift", &fields)
}

/// Dataset drift rule expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=dataset_drift_output_dtype)]
fn pl_dataset_drift(inputs: &[Series]) -> PolarsResult<Series> {
    dataset_drift_fit(inputs)
}

// =============================================================================
// energy_distance_1d / empirical_mmd_bandwidth
// =============================================================================

#[cfg(feature = "python")]
fn energy_distance_1d_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "energy_distance_1d".into(),
        DataType::Struct(vec![Field::new("distance".into(), DataType::Float64)]),
    ))
}

/// Public Rust-callable variant of the `pl_energy_distance_1d` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference, `inputs[1]`: current (f64; nulls and NaN dropped).
///
/// Returns struct{distance}: scipy's `energy_distance` (the square root of the
/// V-statistic `2 E|X-Y| - E|X-X'| - E|Y-Y'|`), evidently's `"ed"` drift score.
/// Invalid data gives NaN.
pub fn energy_distance_1d_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let r = numbers(&inputs[0])?;
    let c = numbers(&inputs[1])?;
    let d = energy_distance_1d(&r, &c).unwrap_or(f64::NAN);
    struct_output("energy_distance_1d", &[f64_field("distance", d)])
}

/// One-dimensional energy distance expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=energy_distance_1d_output_dtype)]
fn pl_energy_distance_1d(inputs: &[Series]) -> PolarsResult<Series> {
    energy_distance_1d_fit(inputs)
}

#[cfg(feature = "python")]
fn empirical_mmd_bandwidth_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "empirical_mmd_bandwidth".into(),
        DataType::Struct(vec![Field::new("bandwidth".into(), DataType::Float64)]),
    ))
}

/// Public Rust-callable variant of the `pl_empirical_mmd_bandwidth` expression shim.
///
/// # Input contract
/// `inputs[0]`: reference sample (f64; nulls and NaN dropped).
///
/// Returns struct{bandwidth}: evidently's Gaussian-kernel bandwidth for the
/// `"empirical_mmd"` test, `sqrt(median(d^2) / 2)` over all pairwise squared
/// differences of the reference (`sqrt(1/2)` when that median is 0). Invalid data gives
/// NaN.
pub fn empirical_mmd_bandwidth_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let r = numbers(&inputs[0])?;
    let b = empirical_mmd_bandwidth(&r).unwrap_or(f64::NAN);
    struct_output("empirical_mmd_bandwidth", &[f64_field("bandwidth", b)])
}

/// Empirical MMD bandwidth expression shim.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=empirical_mmd_bandwidth_output_dtype)]
fn pl_empirical_mmd_bandwidth(inputs: &[Series]) -> PolarsResult<Series> {
    empirical_mmd_bandwidth_fit(inputs)
}
