//! Non-parametric statistical test expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    ad_test_ksamp, brunner_munzel, cvm_test_2sample, epps_singleton_test, kruskal_wallis,
    ks_test_2sample, mann_whitney_u, matched_pairs_rank_biserial, rank_biserial,
    rank_biserial_from_u, wilcoxon_signed_rank, Alternative, CvmMethod,
};

use crate::expressions::output_types::{
    effect_size_output, f64_struct_output, rank_location_output, struct_output,
};
#[cfg(feature = "python")]
use crate::expressions::output_types::{effect_size_output_dtype, rank_location_output_dtype};

/// Helper to parse alternative hypothesis from string
fn parse_alternative(s: &str) -> Alternative {
    match s.to_lowercase().as_str() {
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_mann_whitney_u` expression shim.
///
/// Returns `struct{statistic: f64, p_value: f64, estimate: f64, ci_lower: f64, ci_upper: f64}`.
/// `estimate`/`ci_lower`/`ci_upper` are NaN unless `conf_level` (inputs[5]) is `Some`; a
/// one-sided `alternative` may give an infinite bound, preserved as such.
pub fn mann_whitney_u_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let continuity_correction = inputs[3].bool()?.get(0).unwrap_or(true);
    let exact = inputs[4].bool()?.get(0).unwrap_or(false);
    let conf_level = super::inputs::as_f64(&inputs[5])?.get(0);
    let mu = super::inputs::as_f64(&inputs[6])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    match mann_whitney_u(
        &x_vec,
        &y_vec,
        alternative,
        continuity_correction,
        exact,
        conf_level,
        mu,
    ) {
        Ok(result) => rank_location_output(
            result.statistic,
            result.p_value,
            result.estimate,
            result.conf_int.as_ref().map(|ci| (ci.lower, ci.upper)),
            "mann_whitney_u",
        ),
        Err(_) => rank_location_output(f64::NAN, f64::NAN, None, None, "mann_whitney_u"),
    }
}

/// Mann-Whitney U test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rank_location_output_dtype)]
fn pl_mann_whitney_u(inputs: &[Series]) -> PolarsResult<Series> {
    mann_whitney_u_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_wilcoxon_signed_rank` expression shim.
///
/// Returns `struct{statistic: f64, p_value: f64, estimate: f64, ci_lower: f64, ci_upper: f64}`.
/// `estimate`/`ci_lower`/`ci_upper` are NaN unless `conf_level` (inputs[5]) is `Some`; a
/// one-sided `alternative` may give an infinite bound, preserved as such.
pub fn wilcoxon_signed_rank_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let continuity_correction = inputs[3].bool()?.get(0).unwrap_or(true);
    let exact = inputs[4].bool()?.get(0).unwrap_or(false);
    let conf_level = super::inputs::as_f64(&inputs[5])?.get(0);
    let mu = super::inputs::as_f64(&inputs[6])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    match wilcoxon_signed_rank(
        &x_vec,
        &y_vec,
        alternative,
        continuity_correction,
        exact,
        conf_level,
        mu,
    ) {
        Ok(result) => rank_location_output(
            result.statistic,
            result.p_value,
            result.estimate,
            result.conf_int.as_ref().map(|ci| (ci.lower, ci.upper)),
            "wilcoxon_signed_rank",
        ),
        Err(_) => rank_location_output(f64::NAN, f64::NAN, None, None, "wilcoxon_signed_rank"),
    }
}

/// Wilcoxon signed-rank test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rank_location_output_dtype)]
fn pl_wilcoxon_signed_rank(inputs: &[Series]) -> PolarsResult<Series> {
    wilcoxon_signed_rank_fit(inputs)
}

/// Field names of the `kruskal_wallis` output struct (all Float64); `df` (k - 1)
/// appended in 0.11.0.
const KRUSKAL_FIELDS: [&str; 3] = ["statistic", "p_value", "df"];

/// Output dtype of `kruskal_wallis`: struct{statistic, p_value, df} (all f64).
#[cfg(feature = "python")]
fn kruskal_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = KRUSKAL_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_kruskal_wallis` expression shim.
///
/// # Input contract
/// `inputs[..]`: one f64 Series per group (two or more).
///
/// Returns struct{statistic, p_value, df}: the tie-corrected H statistic, its
/// chi-square p-value and `df = k - 1` (R `kruskal.test`); all NaN on error.
pub fn kruskal_wallis_fit(inputs: &[Series]) -> PolarsResult<Series> {
    // This takes multiple groups as separate series
    let groups: Vec<Vec<f64>> = inputs
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect::<PolarsResult<Vec<_>>>()?;

    let group_refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();

    let vals = match kruskal_wallis(&group_refs) {
        Ok(r) => [r.statistic, r.p_value, r.df],
        Err(_) => [f64::NAN; 3],
    };
    let fields: Vec<(&str, f64)> = KRUSKAL_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("kruskal_wallis", &fields)
}

/// Kruskal-Wallis H test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=kruskal_output_dtype)]
fn pl_kruskal_wallis(inputs: &[Series]) -> PolarsResult<Series> {
    kruskal_wallis_fit(inputs)
}

/// Field names of the `brunner_munzel` output struct (all Float64); everything after
/// `p_value` appended in 0.11.0 (`df`, `estimate` as the `BrunnerMunzel` class; the
/// class's `conf_int` array is split into `ci_lower`, `ci_upper`).
const BRUNNER_MUNZEL_FIELDS: [&str; 6] = [
    "statistic",
    "p_value",
    "df",
    "estimate",
    "ci_lower",
    "ci_upper",
];

/// Output dtype of `brunner_munzel`: struct{statistic, p_value, df, estimate,
/// ci_lower, ci_upper} (all f64).
#[cfg(feature = "python")]
fn brunner_munzel_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = BRUNNER_MUNZEL_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_brunner_munzel` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: alternative (String).
/// `inputs[3]`: alpha (f64; null = no confidence interval).
///
/// Returns struct{statistic, p_value, df, estimate, ci_lower, ci_upper}
/// (R `lawstat::brunner.munzel.test(x, y, alternative, alpha)`): `df` is the
/// Welch-Satterthwaite df, `estimate` is P(X < Y) + 0.5 P(X = Y), and the CI is the
/// two-sided `1 - alpha` interval for `estimate` for every alternative (as upstream);
/// `ci_lower`/`ci_upper` are NaN when `alpha` is null. All NaN on error.
pub fn brunner_munzel_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let alpha = super::inputs::as_f64(&inputs[3])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    let vals = match brunner_munzel(&x_vec, &y_vec, alternative, alpha) {
        Ok(r) => {
            let (lo, hi) = r
                .conf_int
                .as_ref()
                .map_or((f64::NAN, f64::NAN), |ci| (ci.lower, ci.upper));
            [r.statistic, r.p_value, r.df, r.estimate, lo, hi]
        }
        Err(_) => [f64::NAN; 6],
    };
    let fields: Vec<(&str, f64)> = BRUNNER_MUNZEL_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("brunner_munzel", &fields)
}

/// Brunner-Munzel test (robust alternative to Mann-Whitney)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=brunner_munzel_output_dtype)]
fn pl_brunner_munzel(inputs: &[Series]) -> PolarsResult<Series> {
    brunner_munzel_fit(inputs)
}

// ─── Rank-biserial effect sizes ──────────────────────────────────────────────

/// Public Rust-callable variant. Same input contract as the `pl_rank_biserial` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `f64` Series (first sample `x`).
/// - `inputs[1]` — `f64` Series (second sample `y`).
/// - `inputs[2]` — `f64` literal, nullable: `mu` (location shift under the null; `None` means 0.0).
pub fn rank_biserial_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let mu = super::inputs::as_f64(&inputs[2])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    match rank_biserial(&x_vec, &y_vec, mu) {
        Ok(r) => effect_size_output(r, "rank_biserial"),
        Err(_) => effect_size_output(f64::NAN, "rank_biserial"),
    }
}

/// Rank-biserial correlation effect size for the Mann-Whitney U test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=effect_size_output_dtype)]
fn pl_rank_biserial(inputs: &[Series]) -> PolarsResult<Series> {
    rank_biserial_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_matched_pairs_rank_biserial`
/// expression shim.
///
/// # Input contract
/// - `inputs[0]` — `f64` Series (first sample `x`).
/// - `inputs[1]` — `f64` Series (second sample `y`).
/// - `inputs[2]` — `f64` literal, nullable: `mu` (location shift under the null; `None` means 0.0).
pub fn matched_pairs_rank_biserial_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let mu = super::inputs::as_f64(&inputs[2])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    match matched_pairs_rank_biserial(&x_vec, &y_vec, mu) {
        Ok(r) => effect_size_output(r, "matched_pairs_rank_biserial"),
        Err(_) => effect_size_output(f64::NAN, "matched_pairs_rank_biserial"),
    }
}

/// Matched-pairs rank-biserial correlation effect size for the Wilcoxon signed-rank test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=effect_size_output_dtype)]
fn pl_matched_pairs_rank_biserial(inputs: &[Series]) -> PolarsResult<Series> {
    matched_pairs_rank_biserial_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_rank_biserial_from_u` expression
/// shim.
///
/// # Input contract
/// - `inputs[0]` — `f64` literal: `u1`, the Mann-Whitney U statistic of the first sample.
/// - `inputs[1]` — `u32` literal: `n1`, the size of the first sample.
/// - `inputs[2]` — `u32` literal: `n2`, the size of the second sample.
///
/// `rank_biserial_from_u` is infallible upstream (returns NaN when `n1 * n2 == 0`), so this
/// never takes the error branch.
pub fn rank_biserial_from_u_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let u1 = super::inputs::as_f64(&inputs[0])?
        .get(0)
        .unwrap_or(f64::NAN);
    let n1 = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let n2 = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;

    let r = rank_biserial_from_u(u1, n1, n2);
    effect_size_output(r, "rank_biserial_from_u")
}

/// Rank-biserial correlation computed directly from a Mann-Whitney U statistic.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=effect_size_output_dtype)]
fn pl_rank_biserial_from_u(inputs: &[Series]) -> PolarsResult<Series> {
    rank_biserial_from_u_fit(inputs)
}

// =============================================================================
// Two-sample / k-sample distribution tests (anofox-statistics 0.10)
// =============================================================================

/// Output dtype of `ks_test_2sample` / `cvm_test_2sample`:
/// struct{statistic: f64, p_value: f64, exact: bool}.
#[cfg(feature = "python")]
fn two_sample_exact_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("exact".into(), DataType::Boolean),
    ];
    Ok(Field::new(
        "two_sample_test".into(),
        DataType::Struct(fields),
    ))
}

fn two_sample_exact_output(r: Option<(f64, f64, bool)>, name: &str) -> PolarsResult<Series> {
    let (stat, p, exact) = match r {
        Some((s, p, e)) => (s, p, Some(e)),
        None => (f64::NAN, f64::NAN, None),
    };
    struct_output(
        name,
        &[
            Series::new("statistic".into(), &[stat]),
            Series::new("p_value".into(), &[p]),
            Series::new("exact".into(), &[exact]),
        ],
    )
}

/// Read an optional tri-state boolean scalar (`None` when the Series is null).
fn opt_bool(s: &Series) -> PolarsResult<Option<bool>> {
    Ok(s.bool()?.get(0))
}

/// Public Rust-callable variant. Same input contract as the `pl_ks_test_2sample`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: alternative (String,
/// "two-sided" | "less" | "greater"). `inputs[3]`: exact (bool, nullable; null =
/// exact when `n_x * n_y < 10000`, R's default).
///
/// Two-sample Kolmogorov-Smirnov test, R `ks.test(x, y, alternative, exact)`.
/// Errors (empty sample, NaN) give NaN statistic / p-value and a null `exact`.
pub fn ks_test_2sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .into_no_null_iter()
        .collect();
    let y: Vec<f64> = super::inputs::as_f64(&inputs[1])?
        .into_no_null_iter()
        .collect();
    let alternative = parse_alternative(inputs[2].str()?.get(0).unwrap_or("two-sided"));
    let exact = opt_bool(&inputs[3])?;

    let r = ks_test_2sample(&x, &y, alternative, exact)
        .ok()
        .map(|r| (r.statistic, r.p_value, r.exact));
    two_sample_exact_output(r, "ks_test_2sample")
}

/// Two-sample Kolmogorov-Smirnov test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=two_sample_exact_output_dtype)]
fn pl_ks_test_2sample(inputs: &[Series]) -> PolarsResult<Series> {
    ks_test_2sample_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cvm_test_2sample`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: method (String, "auto"
/// | "exact" | "asymptotic"; "auto" is exact when `max(n_x, n_y) <= 20`).
///
/// Two-sample Cramér-von Mises test (Anderson's T, scipy
/// `cramervonmises_2samp`). Errors give NaN statistic / p-value and a null `exact`.
pub fn cvm_test_2sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .into_no_null_iter()
        .collect();
    let y: Vec<f64> = super::inputs::as_f64(&inputs[1])?
        .into_no_null_iter()
        .collect();
    let method = match inputs[2]
        .str()?
        .get(0)
        .unwrap_or("auto")
        .to_lowercase()
        .as_str()
    {
        "exact" => CvmMethod::Exact,
        "asymptotic" => CvmMethod::Asymptotic,
        _ => CvmMethod::Auto,
    };

    let r = cvm_test_2sample(&x, &y, method)
        .ok()
        .map(|r| (r.statistic, r.p_value, r.exact));
    two_sample_exact_output(r, "cvm_test_2sample")
}

/// Two-sample Cramér-von Mises test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=two_sample_exact_output_dtype)]
fn pl_cvm_test_2sample(inputs: &[Series]) -> PolarsResult<Series> {
    cvm_test_2sample_fit(inputs)
}

/// Output dtype of `ad_test_ksamp`: struct{ad: f64, statistic: f64, p_value: f64}.
#[cfg(feature = "python")]
fn ad_ksamp_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("ad".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new("ad_test_ksamp".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_ad_test_ksamp`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: midrank (bool, default true: kSamples version 2, for ties).
/// `inputs[1..]`: one f64 Series per sample (at least two).
///
/// k-sample Anderson-Darling test (Scholz and Stephens, 1987), R
/// `kSamples::ad.test(..., method = "asymptotic")`: `ad` is the criterion (kSamples'
/// `AD`), `statistic` the standardized `T.AD`, `p_value` the asymptotic p-value.
/// Errors give all NaN.
pub fn ad_test_ksamp_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let midrank = inputs[0].bool()?.get(0).unwrap_or(true);
    let groups: Vec<Vec<f64>> = inputs[1..]
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect::<PolarsResult<Vec<_>>>()?;
    let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();

    let (ad, stat, p) = ad_test_ksamp(&refs, midrank)
        .map(|r| (r.ad, r.statistic, r.p_value))
        .unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    f64_struct_output(
        "ad_test_ksamp",
        &[("ad", ad), ("statistic", stat), ("p_value", p)],
    )
}

/// k-sample Anderson-Darling test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ad_ksamp_output_dtype)]
fn pl_ad_test_ksamp(inputs: &[Series]) -> PolarsResult<Series> {
    ad_test_ksamp_fit(inputs)
}

/// Output dtype of `epps_singleton_test`: struct{statistic: f64, p_value: f64, df: u32}.
#[cfg(feature = "python")]
fn epps_singleton_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::UInt32),
    ];
    Ok(Field::new(
        "epps_singleton_test".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant. Same input contract as the
/// `pl_epps_singleton_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: t (List[f64] scalar,
/// nullable; null = upstream default `[0.4, 0.8]`), the points at which the
/// empirical characteristic functions are compared.
///
/// Epps-Singleton two-sample test (scipy `epps_singleton_2samp`). Errors (fewer
/// than 5 observations per sample, non-finite data, invalid `t`, zero IQR) give
/// NaN statistic / p-value and a null `df`.
pub fn epps_singleton_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .into_no_null_iter()
        .collect();
    let y: Vec<f64> = super::inputs::as_f64(&inputs[1])?
        .into_no_null_iter()
        .collect();
    let t: Option<Vec<f64>> = match inputs.get(2) {
        Some(s) if !s.dtype().is_null() => match s.list()?.get_as_series(0) {
            Some(inner) => Some(super::inputs::as_f64(&inner)?.iter().flatten().collect()),
            None => None,
        },
        _ => None,
    };

    let (stat, p, df) = match epps_singleton_test(&x, &y, t.as_deref()) {
        Ok(r) => (r.statistic, r.p_value, Some(r.df as u32)),
        Err(_) => (f64::NAN, f64::NAN, None),
    };
    struct_output(
        "epps_singleton_test",
        &[
            Series::new("statistic".into(), &[stat]),
            Series::new("p_value".into(), &[p]),
            Series::new("df".into(), &[df]),
        ],
    )
}

/// Epps-Singleton two-sample test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=epps_singleton_output_dtype)]
fn pl_epps_singleton_test(inputs: &[Series]) -> PolarsResult<Series> {
    epps_singleton_test_fit(inputs)
}
