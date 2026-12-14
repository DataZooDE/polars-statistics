//! Parametric statistical test expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    cohens_d, cohens_d_one_sample, one_way_anova, repeated_measures_anova, t_test,
    t_test_one_sample, two_way_anova, yuen_test, Alternative, AnovaKind, TTestKind,
};

use crate::expressions::output_types::{effect_size_output, f64_struct_output, struct_output};
#[cfg(feature = "python")]
use crate::expressions::output_types::{
    effect_size_output_dtype, one_way_anova_output_dtype, repeated_measures_anova_output_dtype,
    two_way_anova_output_dtype,
};

/// Helper to parse alternative hypothesis from string
fn parse_alternative(s: &str) -> Alternative {
    match s.to_lowercase().as_str() {
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

/// Field names of the `ttest_ind` / `ttest_paired` output struct (all Float64).
///
/// `statistic`, `p_value` come first (the pre-0.11 schema); `df`, `mean_x`, `mean_y`,
/// `ci_lower`, `ci_upper` were appended in 0.11.0.
const TTEST_TWO_SAMPLE_FIELDS: [&str; 7] = [
    "statistic",
    "p_value",
    "df",
    "mean_x",
    "mean_y",
    "ci_lower",
    "ci_upper",
];

/// Output dtype of `ttest_ind` / `ttest_paired`:
/// struct{statistic, p_value, df, mean_x, mean_y, ci_lower, ci_upper} (all f64).
#[cfg(feature = "python")]
fn ttest_two_sample_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = TTEST_TWO_SAMPLE_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Build the two-sample t-test output struct. `Err` (and an absent upstream value)
/// gives NaN; `mean_y` is NaN for the paired test, whose `mean_x` is the mean of the
/// differences `x - y` (upstream `TTestResult`). One-sided alternatives give an
/// infinite CI bound, as R `t.test`.
fn ttest_two_sample_output(
    result: anofox_statistics::Result<anofox_statistics::TTestResult>,
    name: &str,
) -> PolarsResult<Series> {
    let vals = match result {
        Ok(r) => {
            let (lo, hi) = r
                .conf_int
                .as_ref()
                .map_or((f64::NAN, f64::NAN), |ci| (ci.lower, ci.upper));
            [
                r.statistic,
                r.p_value,
                r.df,
                r.mean_x,
                r.mean_y.unwrap_or(f64::NAN),
                lo,
                hi,
            ]
        }
        Err(_) => [f64::NAN; 7],
    };
    let fields: Vec<(&str, f64)> = TTEST_TWO_SAMPLE_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output(name, &fields)
}

/// Public Rust-callable variant. Same input contract as the `pl_ttest_ind` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: alternative (String).
/// `inputs[3]`: equal_var (bool; true = Student, false = Welch). `inputs[4]`: mu (f64).
/// `inputs[5]`: conf_level (f64).
///
/// Returns struct{statistic, p_value, df, mean_x, mean_y, ci_lower, ci_upper}
/// (R `t.test(x, y, var.equal =, mu =, conf.level =)`); all NaN on error.
pub fn ttest_ind_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let equal_var = inputs[3].bool()?.get(0).unwrap_or(false);
    let mu = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.0);
    let conf_level = super::inputs::as_f64(&inputs[5])?.get(0).unwrap_or(0.95);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);
    let kind = if equal_var {
        TTestKind::Student
    } else {
        TTestKind::Welch
    };

    ttest_two_sample_output(
        t_test(&x_vec, &y_vec, kind, alternative, mu, Some(conf_level)),
        "ttest_ind",
    )
}

/// Independent samples t-test from raw data
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ttest_two_sample_output_dtype)]
fn pl_ttest_ind(inputs: &[Series]) -> PolarsResult<Series> {
    ttest_ind_fit(inputs)
}

/// Field names of the `ttest_1samp` output struct (all Float64).
const TTEST_1SAMP_FIELDS: [&str; 7] = [
    "statistic",
    "df",
    "p_value",
    "estimate",
    "ci_lower",
    "ci_upper",
    "cohens_d",
];

/// Output dtype of `ttest_1samp`:
/// struct{statistic, df, p_value, estimate, ci_lower, ci_upper, cohens_d} (all f64).
#[cfg(feature = "python")]
fn ttest_1samp_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = TTEST_1SAMP_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("ttest_1samp".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_ttest_1samp` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64 Series). `inputs[1]`: alternative (String, default
/// "two-sided"). `inputs[2]`: mu (f64, default 0). `inputs[3]`: conf_level (f64,
/// default 0.95).
///
/// One-sample t-test (R `t.test(x, mu = mu, alternative = , conf.level = )`,
/// upstream `t_test_one_sample`) plus Cohen's d `(mean(x) - mu) / sd(x)`
/// (upstream `cohens_d_one_sample`). One-sided alternatives give an infinite CI
/// bound. Fewer than 2 observations or an invalid `conf_level` give all NaN.
pub fn ttest_1samp_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let alt_str = inputs[1].str()?.get(0).unwrap_or("two-sided");
    let mu = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.0);
    let conf_level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let alternative = parse_alternative(alt_str);

    let mut vals = [f64::NAN; 7];
    if let Ok(r) = t_test_one_sample(&x_vec, alternative, mu, Some(conf_level)) {
        let (lo, hi) = r
            .conf_int
            .as_ref()
            .map_or((f64::NAN, f64::NAN), |ci| (ci.lower, ci.upper));
        let d = cohens_d_one_sample(&x_vec, mu).unwrap_or(f64::NAN);
        vals = [r.statistic, r.df, r.p_value, r.mean_x, lo, hi, d];
    }
    let fields: Vec<(&str, f64)> = TTEST_1SAMP_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("ttest_1samp", &fields)
}

/// One-sample t-test with confidence interval and Cohen's d.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ttest_1samp_output_dtype)]
fn pl_ttest_1samp(inputs: &[Series]) -> PolarsResult<Series> {
    ttest_1samp_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_ttest_paired` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64, row-aligned with x). `inputs[2]`:
/// alternative (String). `inputs[3]`: mu (f64). `inputs[4]`: conf_level (f64).
///
/// Same output struct as [`ttest_ind_fit`]; `mean_x` is the mean difference
/// `mean(x - y)` and `mean_y` is NaN (R `t.test(x, y, paired = TRUE)`).
pub fn ttest_paired_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let mu = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.0);
    let conf_level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    ttest_two_sample_output(
        t_test(
            &x_vec,
            &y_vec,
            TTestKind::Paired,
            alternative,
            mu,
            Some(conf_level),
        ),
        "ttest_paired",
    )
}

/// Paired samples t-test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ttest_two_sample_output_dtype)]
fn pl_ttest_paired(inputs: &[Series]) -> PolarsResult<Series> {
    ttest_paired_fit(inputs)
}

/// Field names of the `brown_forsythe` output struct (all Float64); `df1`, `df2`
/// appended in 0.11.0.
const BROWN_FORSYTHE_FIELDS: [&str; 4] = ["statistic", "p_value", "df1", "df2"];

/// Output dtype of `brown_forsythe`: struct{statistic, p_value, df1, df2} (all f64).
#[cfg(feature = "python")]
fn brown_forsythe_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = BROWN_FORSYTHE_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_brown_forsythe` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64).
///
/// Returns struct{statistic, p_value, df1, df2}: the median-centred Levene F
/// (R `car::leveneTest(center = median)`) with `df1 = k - 1`, `df2 = N - k`;
/// all NaN on error.
pub fn brown_forsythe_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    // brown_forsythe takes a slice of slices
    let groups: [&[f64]; 2] = [x_vec.as_slice(), y_vec.as_slice()];

    let vals = match anofox_statistics::brown_forsythe(&groups) {
        Ok(r) => [r.statistic, r.p_value, r.df1, r.df2],
        Err(_) => [f64::NAN; 4],
    };
    let fields: Vec<(&str, f64)> = BROWN_FORSYTHE_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("brown_forsythe", &fields)
}

/// Brown-Forsythe test for equal variances
#[cfg(feature = "python")]
#[polars_expr(output_type_func=brown_forsythe_output_dtype)]
fn pl_brown_forsythe(inputs: &[Series]) -> PolarsResult<Series> {
    brown_forsythe_fit(inputs)
}

/// Field names of the `yuen_test` output struct (all Float64); everything after
/// `p_value` appended in 0.11.0 (names as the `YuenTest` class).
const YUEN_FIELDS: [&str; 8] = [
    "statistic",
    "p_value",
    "df",
    "diff",
    "trimmed_mean_x",
    "trimmed_mean_y",
    "ci_lower",
    "ci_upper",
];

/// Output dtype of `yuen_test`: struct{statistic, p_value, df, diff, trimmed_mean_x,
/// trimmed_mean_y, ci_lower, ci_upper} (all f64).
#[cfg(feature = "python")]
fn yuen_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = YUEN_FIELDS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_yuen_test` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64). `inputs[2]`: trim (f64).
/// `inputs[3]`: alternative (String). `inputs[4]`: conf_level (f64).
///
/// Returns struct{statistic, p_value, df, diff, trimmed_mean_x, trimmed_mean_y,
/// ci_lower, ci_upper} (R `WRS2::yuen`); `diff = trimmed_mean_x - trimmed_mean_y`.
/// The CI is always the two-sided `conf_level` interval for `diff` (as `WRS2::yuen`),
/// whatever the alternative. All NaN on error.
pub fn yuen_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let trim = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.2);
    let alt_str = inputs[3].str()?.get(0).unwrap_or("two-sided");
    let conf_level = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.95);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    let vals = match yuen_test(&x_vec, &y_vec, trim, alternative, Some(conf_level)) {
        Ok(r) => {
            let (lo, hi) = r
                .conf_int
                .as_ref()
                .map_or((f64::NAN, f64::NAN), |ci| (ci.lower, ci.upper));
            [
                r.statistic,
                r.p_value,
                r.df,
                r.diff,
                r.trimmed_mean_x,
                r.trimmed_mean_y,
                lo,
                hi,
            ]
        }
        Err(_) => [f64::NAN; 8],
    };
    let fields: Vec<(&str, f64)> = YUEN_FIELDS.iter().copied().zip(vals).collect();
    f64_struct_output("yuen_test", &fields)
}

/// Yuen's test for trimmed means (robust alternative to t-test)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=yuen_output_dtype)]
fn pl_yuen_test(inputs: &[Series]) -> PolarsResult<Series> {
    yuen_test_fit(inputs)
}

// ─── Effect sizes ────────────────────────────────────────────────────────────

/// Parse a Cohen's d `kind` string into [`TTestKind`]. Unrecognized values fall
/// back to [`TTestKind::Student`] (the Python builder validates `kind` before
/// this point is reached, so this is a defensive default, not a user-facing
/// error path).
fn parse_cohens_d_kind(s: &str) -> TTestKind {
    match s.to_lowercase().as_str() {
        "welch" => TTestKind::Welch,
        "paired" => TTestKind::Paired,
        _ => TTestKind::Student,
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_cohens_d` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `f64` Series (first sample `x`).
/// - `inputs[1]` — `f64` Series (second sample `y`).
/// - `inputs[2]` — `String` literal: `kind` (`"student"` | `"welch"` | `"paired"`).
/// - `inputs[3]` — `f64` literal: `mu`, the null value of the mean difference.
pub fn cohens_d_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let kind_str = inputs[2].str()?.get(0).unwrap_or("student");
    let mu = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let kind = parse_cohens_d_kind(kind_str);

    match cohens_d(&x_vec, &y_vec, kind, mu) {
        Ok(d) => effect_size_output(d, "cohens_d"),
        Err(_) => effect_size_output(f64::NAN, "cohens_d"),
    }
}

/// Cohen's d (standardised mean difference) for two-sample, Welch, or paired t-tests.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=effect_size_output_dtype)]
fn pl_cohens_d(inputs: &[Series]) -> PolarsResult<Series> {
    cohens_d_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cohens_d_one_sample` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `f64` Series (sample `x`).
/// - `inputs[1]` — `f64` literal: `mu`, the null value of the mean.
pub fn cohens_d_one_sample_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let mu = super::inputs::as_f64(&inputs[1])?.get(0).unwrap_or(0.0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();

    match cohens_d_one_sample(&x_vec, mu) {
        Ok(d) => effect_size_output(d, "cohens_d_one_sample"),
        Err(_) => effect_size_output(f64::NAN, "cohens_d_one_sample"),
    }
}

/// Cohen's d (standardised mean difference) for a one-sample t-test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=effect_size_output_dtype)]
fn pl_cohens_d_one_sample(inputs: &[Series]) -> PolarsResult<Series> {
    cohens_d_one_sample_fit(inputs)
}

// ─── ANOVA family ────────────────────────────────────────────────────────────

/// Helper to parse ANOVA kind from string
fn parse_anova_kind(s: &str) -> AnovaKind {
    match s.to_lowercase().as_str() {
        "welch" => AnovaKind::Welch,
        _ => AnovaKind::Fisher,
    }
}

/// One-row `List(Float64)` field Series holding `v` (empty list for an empty `v`).
fn list_f64_field(name: &str, v: &[f64]) -> Series {
    Series::new(name.into(), [Series::new("".into(), v)])
}

/// One-row `List(UInt32)` field Series holding `v` (empty list for an empty `v`).
fn list_u32_field(name: &str, v: &[u32]) -> Series {
    Series::new(name.into(), [Series::new("".into(), v)])
}

/// One-row `List(List(Float64))` field Series holding the rows of `m` (outer index =
/// row). An empty `m` gives an empty outer list.
fn list_list_f64_field(name: &str, m: &[Vec<f64>]) -> Series {
    let outer = if m.is_empty() {
        Series::new_empty("".into(), &DataType::List(Box::new(DataType::Float64)))
    } else {
        let rows: Vec<Series> = m
            .iter()
            .map(|r| Series::new("".into(), r.as_slice()))
            .collect();
        Series::new("".into(), rows)
    };
    Series::new(name.into(), [outer])
}

/// Build the one_way_anova output struct. `None` (error) gives NaN scalars,
/// `n_groups = 0` and empty lists.
fn one_way_anova_output(r: Option<&anofox_statistics::OneWayAnovaResult>) -> PolarsResult<Series> {
    let nan = f64::NAN;
    let Some(r) = r else {
        return struct_output(
            "one_way_anova",
            &[
                Series::new("statistic".into(), &[nan]),
                Series::new("df_between".into(), &[nan]),
                Series::new("df_within".into(), &[nan]),
                Series::new("p_value".into(), &[nan]),
                Series::new("ss_between".into(), &[nan]),
                Series::new("ss_within".into(), &[nan]),
                Series::new("ms_between".into(), &[nan]),
                Series::new("ms_within".into(), &[nan]),
                Series::new("eta_squared".into(), &[nan]),
                Series::new("n_groups".into(), &[0u32]),
                list_u32_field("group_sizes", &[]),
                list_f64_field("group_means", &[]),
                Series::new("grand_mean".into(), &[nan]),
                Series::new("ss_total".into(), &[nan]),
            ],
        );
    };
    // Prefer ss_between / ss_total when the crate supplies ss_total; otherwise
    // fall back to ss_between / (ss_between + ss_within), which equals eta-squared
    // for a one-way design (ss_total = ss_between + ss_within). This keeps eta²
    // finite for Fisher fits where ss_total is not populated (WR-02).
    let eta_sq = match (r.ss_between, r.ss_total) {
        (Some(ssb), Some(sst)) if sst > 0.0 => ssb / sst,
        (Some(ssb), _) => match r.ss_within {
            Some(ssw) if (ssb + ssw) > 0.0 => ssb / (ssb + ssw),
            _ => nan,
        },
        _ => nan,
    };
    let sizes: Vec<u32> = r.group_sizes.iter().map(|&n| n as u32).collect();
    struct_output(
        "one_way_anova",
        &[
            Series::new("statistic".into(), &[r.statistic]),
            Series::new("df_between".into(), &[r.df_between]),
            Series::new("df_within".into(), &[r.df_within]),
            Series::new("p_value".into(), &[r.p_value]),
            Series::new("ss_between".into(), &[r.ss_between.unwrap_or(nan)]),
            Series::new("ss_within".into(), &[r.ss_within.unwrap_or(nan)]),
            Series::new("ms_between".into(), &[r.ms_between.unwrap_or(nan)]),
            Series::new("ms_within".into(), &[r.ms_within.unwrap_or(nan)]),
            Series::new("eta_squared".into(), &[eta_sq]),
            Series::new("n_groups".into(), &[r.n_groups as u32]),
            list_u32_field("group_sizes", &sizes),
            list_f64_field("group_means", &r.group_means),
            Series::new("grand_mean".into(), &[r.grand_mean.unwrap_or(nan)]),
            Series::new("ss_total".into(), &[r.ss_total.unwrap_or(nan)]),
        ],
    )
}

/// One-way ANOVA (Fisher or Welch) from separate group Series.
///
/// Computes an F-test (Fisher variant) or Welch's F-test across two or more independent
/// groups. The Fisher variant assumes equal variances (homoscedasticity); the Welch variant
/// does not and is robust to heteroscedasticity.
///
/// # Input contract
/// - `inputs[0..n-1]` — `f64` Series, one per group (variable arity, ≥ 2 groups).
///   Each Series holds the raw values for one group; non-finite values are pre-filtered
///   by the Python expression builder.
/// - `inputs[n-1]` — `String` literal: `"fisher"` | `"welch"` (the `kind` selector).
///   The last input is always the kind literal; all preceding inputs are group data.
///
/// # Output struct fields
/// Returns a one-row `Struct` Series named `"one_way_anova"` with fields:
/// - `statistic: f64` — F-statistic (or Welch's F-statistic).
/// - `df_between: f64` — Degrees of freedom between groups (k - 1).
/// - `df_within: f64` — Degrees of freedom within groups (N - k), or Satterthwaite
///   approximation for Welch's.
/// - `p_value: f64` — p-value from the F-distribution.
/// - `ss_between: f64` — Sum of squares between groups (`NaN` for Welch).
/// - `ss_within: f64` — Sum of squares within groups (`NaN` for Welch).
/// - `ms_between: f64` — Mean square between groups (`NaN` for Welch).
/// - `ms_within: f64` — Mean square within groups (`NaN` for Welch).
/// - `eta_squared: f64` — Effect size η² = SS_between / SS_total (`NaN` for Welch).
/// - `n_groups: u32` — Number of groups k.
/// - `group_sizes: List(u32)` — Size of each group, in argument order (0.11.0).
/// - `group_means: List(f64)` — Mean of each group, in argument order (0.11.0).
/// - `grand_mean: f64` — Mean of all observations (`NaN` for Welch, as upstream; 0.11.0).
/// - `ss_total: f64` — Total sum of squares (`NaN` for Welch; 0.11.0).
///
/// Returns NaN scalars, `n_groups = 0` and empty lists on fewer than 2 groups or on
/// solver error.
pub fn one_way_anova_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 3 {
        // Need at least 2 groups + the kind literal
        return one_way_anova_output(None);
    }
    let kind_series = &inputs[inputs.len() - 1];
    let kind_str = kind_series.str()?.get(0).unwrap_or("fisher");
    let kind = parse_anova_kind(kind_str);

    // Collect all group Series except the last (kind literal)
    let group_series = &inputs[..inputs.len() - 1];
    let groups: Vec<Vec<f64>> = group_series
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect::<PolarsResult<Vec<_>>>()?;

    let group_refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();

    one_way_anova_output(one_way_anova(&group_refs, kind).ok().as_ref())
}

/// One-way ANOVA expression shim (FFI entry point).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=one_way_anova_output_dtype)]
fn pl_one_way_anova(inputs: &[Series]) -> PolarsResult<Series> {
    one_way_anova_fit(inputs)
}

/// One flattened ANOVA table row: (ss, df, ms, F, p), with NaN for an absent F / p.
fn anova_row_vals(row: &anofox_statistics::AnovaTableRow) -> [f64; 5] {
    [
        row.ss,
        row.df,
        row.ms,
        row.f_statistic.unwrap_or(f64::NAN),
        row.p_value.unwrap_or(f64::NAN),
    ]
}

/// Build the two_way_anova output struct. `None` (error) gives NaN scalars, zero
/// counts and empty lists.
fn two_way_anova_output(r: Option<&anofox_statistics::TwoWayAnovaResult>) -> PolarsResult<Series> {
    let nan_row = [f64::NAN; 5];
    let (a, b, ab, res, tot) = match r {
        Some(r) => (
            anova_row_vals(&r.factor_a),
            anova_row_vals(&r.factor_b),
            anova_row_vals(&r.interaction),
            anova_row_vals(&r.residual),
            anova_row_vals(&r.total),
        ),
        None => (nan_row, nan_row, nan_row, nan_row, nan_row),
    };
    let grand_mean = r.map_or(f64::NAN, |r| r.grand_mean);
    let n = r.map_or(0u32, |r| r.n as u32);
    let levels_a = r.map_or(0u32, |r| r.levels_a as u32);
    let levels_b = r.map_or(0u32, |r| r.levels_b as u32);
    let empty: Vec<Vec<f64>> = Vec::new();
    let cell_means = r.map_or(&empty, |r| &r.cell_means);
    let mm_a: &[f64] = r.map_or(&[], |r| &r.marginal_means_a);
    let mm_b: &[f64] = r.map_or(&[], |r| &r.marginal_means_b);
    let f = |name: &str, v: f64| Series::new(name.into(), &[v]);
    struct_output(
        "two_way_anova",
        &[
            // Factor A main effect
            f("a_ss", a[0]),
            f("a_df", a[1]),
            f("a_ms", a[2]),
            f("a_f", a[3]),
            f("a_p_value", a[4]),
            // Factor B main effect
            f("b_ss", b[0]),
            f("b_df", b[1]),
            f("b_ms", b[2]),
            f("b_f", b[3]),
            f("b_p_value", b[4]),
            // A×B interaction
            f("ab_ss", ab[0]),
            f("ab_df", ab[1]),
            f("ab_ms", ab[2]),
            f("ab_f", ab[3]),
            f("ab_p_value", ab[4]),
            // Residual
            f("residual_ss", res[0]),
            f("residual_df", res[1]),
            f("residual_ms", res[2]),
            // Summary
            f("grand_mean", grand_mean),
            Series::new("n".into(), &[n]),
            // Appended in 0.11.0
            Series::new("levels_a".into(), &[levels_a]),
            Series::new("levels_b".into(), &[levels_b]),
            f("total_ss", tot[0]),
            f("total_df", tot[1]),
            f("total_ms", tot[2]),
            list_list_f64_field("cell_means", cell_means),
            list_f64_field("marginal_means_a", mm_a),
            list_f64_field("marginal_means_b", mm_b),
        ],
    )
}

/// Two-way ANOVA from value + two integer-coded factor Series.
///
/// Input contract:
///   inputs[0] — f64 Series (dependent variable values)
///   inputs[1] — u32 Series (factor A levels, 0-indexed; encoded by Python builder)
///   inputs[2] — u32 Series (factor B levels, 0-indexed; encoded by Python builder)
///
/// Besides the flattened A / B / A×B / residual rows, `grand_mean` and `n`, the struct
/// carries (0.11.0) `levels_a`, `levels_b` (u32), the total row `total_ss`,
/// `total_df`, `total_ms`, `cell_means` (`List(List(f64))`, outer index = factor A
/// code, inner index = factor B code) and `marginal_means_a` / `marginal_means_b`
/// (`List(f64)`, indexed by level code; unweighted means of the observations at that
/// level). Errors give NaN scalars, zero counts and empty lists.
pub fn two_way_anova_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 3 {
        return two_way_anova_output(None);
    }
    let values: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .into_no_null_iter()
        .collect();
    let factor_a: Vec<usize> = super::inputs::as_u32(&inputs[1])?
        .into_no_null_iter()
        .map(|v| v as usize)
        .collect();
    let factor_b: Vec<usize> = super::inputs::as_u32(&inputs[2])?
        .into_no_null_iter()
        .map(|v| v as usize)
        .collect();

    two_way_anova_output(two_way_anova(&values, &factor_a, &factor_b).ok().as_ref())
}

/// Two-way ANOVA expression shim (FFI entry point).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=two_way_anova_output_dtype)]
fn pl_two_way_anova(inputs: &[Series]) -> PolarsResult<Series> {
    two_way_anova_fit(inputs)
}

/// Build the repeated_measures_anova output struct. `None` (error / unbalanced
/// design) gives NaN scalars and empty lists. Sphericity / correction fields are NaN
/// when upstream does not compute them (k < 3 or `compute_sphericity = false`).
fn repeated_measures_anova_output(
    r: Option<&anofox_statistics::RmAnovaResult>,
) -> PolarsResult<Series> {
    let nan = f64::NAN;
    let nan_row = [nan; 5];
    let (ws, subj, err) = match r {
        Some(r) => (
            anova_row_vals(&r.within_subjects),
            anova_row_vals(&r.subjects),
            anova_row_vals(&r.error),
        ),
        None => (nan_row, nan_row, nan_row),
    };
    let sph = r.and_then(|r| r.sphericity.as_ref());
    let gg = r.and_then(|r| r.greenhouse_geisser.as_ref());
    let hf = r.and_then(|r| r.huynh_feldt.as_ref());
    let f = |name: &str, v: f64| Series::new(name.into(), &[v]);
    struct_output(
        "repeated_measures_anova",
        &[
            // Within-subjects (condition) effect
            f("ws_f", ws[3]),
            f("ws_df", ws[1]),
            f("ws_ss", ws[0]),
            f("ws_ms", ws[2]),
            f("ws_p_value", ws[4]),
            // Error term
            f("error_df", err[1]),
            f("error_ss", err[0]),
            f("error_ms", err[2]),
            // Mauchly / Greenhouse-Geisser / Huynh-Feldt
            f("mauchly_w", sph.map_or(nan, |s| s.w)),
            f("mauchly_p_value", sph.map_or(nan, |s| s.p_value)),
            f("gg_epsilon", gg.map_or(nan, |g| g.epsilon)),
            f("gg_p_value", gg.map_or(nan, |g| g.p_value)),
            f("hf_epsilon", hf.map_or(nan, |h| h.epsilon)),
            f("hf_p_value", hf.map_or(nan, |h| h.p_value)),
            // Summary
            f("grand_mean", r.map_or(nan, |r| r.grand_mean)),
            // Appended in 0.11.0
            f("subjects_ss", subj[0]),
            f("subjects_df", subj[1]),
            f("subjects_ms", subj[2]),
            f("mauchly_chi_square", sph.map_or(nan, |s| s.chi_square)),
            f("mauchly_df", sph.map_or(nan, |s| s.df)),
            f("gg_df_num", gg.map_or(nan, |g| g.df_num_corrected)),
            f("gg_df_den", gg.map_or(nan, |g| g.df_den_corrected)),
            f("hf_df_num", hf.map_or(nan, |h| h.df_num_corrected)),
            f("hf_df_den", hf.map_or(nan, |h| h.df_den_corrected)),
            list_f64_field("condition_means", r.map_or(&[], |r| &r.condition_means)),
            list_f64_field("subject_means", r.map_or(&[], |r| &r.subject_means)),
        ],
    )
}

/// Repeated-measures ANOVA from long-format data (value + subject + condition).
///
/// Input contract:
///   inputs[0] — f64 Series (observed value)
///   inputs[1] — u32 Series (subject ID, 0-indexed; encoded by Python builder)
///   inputs[2] — u32 Series (condition label, 0-indexed; encoded by Python builder)
///   inputs[3] — bool literal (compute_sphericity)
///
/// The long-format data is pivoted to a subjects × conditions matrix internally, with
/// subjects and conditions ordered by code (the order of `subject_means` /
/// `condition_means`).
///
/// Besides the within-subjects / error rows, sphericity, corrections and
/// `grand_mean`, the struct carries (0.11.0) the subjects row `subjects_ss`,
/// `subjects_df`, `subjects_ms`; Mauchly's `mauchly_chi_square`, `mauchly_df`; the
/// corrected dfs `gg_df_num`, `gg_df_den`, `hf_df_num`, `hf_df_den` (NaN when the
/// correction is not computed); and `condition_means`, `subject_means` (`List(f64)`).
/// Returns the all-NaN / empty-list error struct if the design is unbalanced (pitfall 3).
pub fn repeated_measures_anova_fit(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() < 4 {
        return repeated_measures_anova_output(None);
    }
    let values: Vec<f64> = super::inputs::as_f64(&inputs[0])?
        .into_no_null_iter()
        .collect();
    let subjects: Vec<u32> = super::inputs::as_u32(&inputs[1])?
        .into_no_null_iter()
        .collect();
    let conditions: Vec<u32> = super::inputs::as_u32(&inputs[2])?
        .into_no_null_iter()
        .collect();
    let compute_sphericity = inputs[3].bool()?.get(0).unwrap_or(true);

    if values.is_empty() {
        return repeated_measures_anova_output(None);
    }

    // Collect unique subjects and conditions (preserving insertion order)
    let mut unique_subjects: Vec<u32> = Vec::new();
    for &s in &subjects {
        if !unique_subjects.contains(&s) {
            unique_subjects.push(s);
        }
    }
    let mut unique_conditions: Vec<u32> = Vec::new();
    for &c in &conditions {
        if !unique_conditions.contains(&c) {
            unique_conditions.push(c);
        }
    }
    // Order subjects and conditions by code. The Python builder's codes are dense
    // ranks of the labels, so this is sorted-label order, which is the order of
    // `subject_means` / `condition_means`. The ANOVA itself is permutation-invariant.
    unique_subjects.sort_unstable();
    unique_conditions.sort_unstable();
    let n_subjects = unique_subjects.len();
    let n_conditions = unique_conditions.len();

    // Build subject × condition lookup
    use std::collections::HashMap;
    let mut cell_map: HashMap<(u32, u32), f64> = HashMap::new();
    for i in 0..values.len() {
        cell_map.insert((subjects[i], conditions[i]), values[i]);
    }

    // Validate balanced design: every subject must have exactly n_conditions entries
    for &subj in &unique_subjects {
        let count = subjects.iter().filter(|&&s| s == subj).count();
        if count != n_conditions {
            return repeated_measures_anova_output(None);
        }
    }

    // Build matrix: data[subject_i] = Vec<f64> across conditions in order
    let mut matrix: Vec<Vec<f64>> = Vec::with_capacity(n_subjects);
    for &subj in &unique_subjects {
        let row: Vec<f64> = unique_conditions
            .iter()
            .map(|&cond| *cell_map.get(&(subj, cond)).unwrap_or(&f64::NAN))
            .collect();
        matrix.push(row);
    }

    let matrix_refs: Vec<&[f64]> = matrix.iter().map(|r| r.as_slice()).collect();

    repeated_measures_anova_output(
        repeated_measures_anova(&matrix_refs, compute_sphericity)
            .ok()
            .as_ref(),
    )
}

/// Repeated-measures ANOVA expression shim (FFI entry point).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=repeated_measures_anova_output_dtype)]
fn pl_repeated_measures_anova(inputs: &[Series]) -> PolarsResult<Series> {
    repeated_measures_anova_fit(inputs)
}
