//! Common output types for statistical test expressions.

use polars::prelude::*;

/// Standard output dtype for statistical tests: struct{statistic: f64, p_value: f64}
pub fn stats_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Create output Series from statistic and p-value
pub fn generic_stats_output(statistic: f64, p_value: f64, name: &str) -> PolarsResult<Series> {
    let stat_series = Series::new("statistic".into(), vec![statistic]);
    let pval_series = Series::new("p_value".into(), vec![p_value]);

    StructChunked::from_series(
        name.into(),
        stat_series.len(),
        [&stat_series, &pval_series].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for effect-size expressions (Cohen's d, rank-biserial family):
/// struct{estimate: f64}
pub fn effect_size_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![Field::new("estimate".into(), DataType::Float64)];
    Ok(Field::new("effect_size".into(), DataType::Struct(fields)))
}

/// Create output Series for an effect-size expression from a single estimate.
pub fn effect_size_output(estimate: f64, name: &str) -> PolarsResult<Series> {
    let estimate_series = Series::new("estimate".into(), vec![estimate]);

    StructChunked::from_series(
        name.into(),
        estimate_series.len(),
        [&estimate_series].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for rank-based location-shift tests (Mann-Whitney U, Wilcoxon signed-rank):
/// struct{statistic: f64, p_value: f64, estimate: f64, ci_lower: f64, ci_upper: f64}
///
/// `estimate`/`ci_lower`/`ci_upper` are NaN unless `conf_level` was supplied to the test,
/// matching R's `wilcox.test`, which only reports `estimate`/`conf.int` when
/// `conf.int = TRUE`. One-sided alternatives may report an infinite bound; that is
/// preserved as a Float64 infinity, never collapsed to NaN.
pub fn rank_location_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("estimate".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
    ];
    Ok(Field::new("stats".into(), DataType::Struct(fields)))
}

/// Create output Series for a rank-based location-shift test: statistic, p-value, and the
/// Hodges-Lehmann estimate / confidence interval. `estimate`/`ci` are `None` when the test
/// was run without `conf_level`, which this fills with NaN (matching R's behaviour of only
/// reporting them when `conf.int = TRUE`). Infinite CI bounds (one-sided alternatives) are
/// preserved as given.
pub fn rank_location_output(
    statistic: f64,
    p_value: f64,
    estimate: Option<f64>,
    ci: Option<(f64, f64)>,
    name: &str,
) -> PolarsResult<Series> {
    let (ci_lower, ci_upper) = ci.unwrap_or((f64::NAN, f64::NAN));
    let stat_series = Series::new("statistic".into(), vec![statistic]);
    let pval_series = Series::new("p_value".into(), vec![p_value]);
    let estimate_series = Series::new("estimate".into(), vec![estimate.unwrap_or(f64::NAN)]);
    let ci_lower_series = Series::new("ci_lower".into(), vec![ci_lower]);
    let ci_upper_series = Series::new("ci_upper".into(), vec![ci_upper]);

    StructChunked::from_series(
        name.into(),
        stat_series.len(),
        [
            &stat_series,
            &pval_series,
            &estimate_series,
            &ci_lower_series,
            &ci_upper_series,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for Fisher's exact test (with confidence interval):
/// struct{statistic: f64, p_value: f64, ci_lower: f64, ci_upper: f64}
pub fn fisher_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
    ];
    Ok(Field::new("fisher_exact".into(), DataType::Struct(fields)))
}

/// Create output Series for Fisher's exact test: odds ratio (as `statistic`),
/// p-value, and the confidence interval bounds.
pub fn fisher_output(
    odds_ratio: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
    name: &str,
) -> PolarsResult<Series> {
    let stat_series = Series::new("statistic".into(), vec![odds_ratio]);
    let pval_series = Series::new("p_value".into(), vec![p_value]);
    let ci_lower_series = Series::new("ci_lower".into(), vec![ci_lower]);
    let ci_upper_series = Series::new("ci_upper".into(), vec![ci_upper]);

    StructChunked::from_series(
        name.into(),
        stat_series.len(),
        [
            &stat_series,
            &pval_series,
            &ci_lower_series,
            &ci_upper_series,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for the Jarque-Bera normality test:
/// struct{statistic: f64, p_value: f64, skewness: f64, kurtosis: f64, n: u32}
pub fn jarque_bera_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("skewness".into(), DataType::Float64),
        Field::new("kurtosis".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
    ];
    Ok(Field::new("jarque_bera".into(), DataType::Struct(fields)))
}

/// Create output Series for the Jarque-Bera normality test.
pub fn jarque_bera_output(
    statistic: f64,
    p_value: f64,
    skewness: f64,
    kurtosis: f64,
    n: u32,
    name: &str,
) -> PolarsResult<Series> {
    let stat_series = Series::new("statistic".into(), vec![statistic]);
    let pval_series = Series::new("p_value".into(), vec![p_value]);
    let skew_series = Series::new("skewness".into(), vec![skewness]);
    let kurt_series = Series::new("kurtosis".into(), vec![kurtosis]);
    let n_series = Series::new("n".into(), vec![n]);

    StructChunked::from_series(
        name.into(),
        stat_series.len(),
        [
            &stat_series,
            &pval_series,
            &skew_series,
            &kurt_series,
            &n_series,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for percentile bootstrap confidence intervals:
/// struct{estimate: f64, se: f64, ci_lower: f64, ci_upper: f64, conf_level: f64, n_bootstrap: u32}
pub fn bootstrap_ci_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("estimate".into(), DataType::Float64),
        Field::new("se".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
        Field::new("conf_level".into(), DataType::Float64),
        Field::new("n_bootstrap".into(), DataType::UInt32),
    ];
    Ok(Field::new("bootstrap_ci".into(), DataType::Struct(fields)))
}

/// Create output Series for a percentile bootstrap confidence interval.
pub fn bootstrap_ci_output(
    estimate: f64,
    se: f64,
    ci_lower: f64,
    ci_upper: f64,
    conf_level: f64,
    n_bootstrap: u32,
    name: &str,
) -> PolarsResult<Series> {
    let estimate_series = Series::new("estimate".into(), vec![estimate]);
    let se_series = Series::new("se".into(), vec![se]);
    let ci_lower_series = Series::new("ci_lower".into(), vec![ci_lower]);
    let ci_upper_series = Series::new("ci_upper".into(), vec![ci_upper]);
    let conf_level_series = Series::new("conf_level".into(), vec![conf_level]);
    let n_bootstrap_series = Series::new("n_bootstrap".into(), vec![n_bootstrap]);

    StructChunked::from_series(
        name.into(),
        estimate_series.len(),
        [
            &estimate_series,
            &se_series,
            &ci_lower_series,
            &ci_upper_series,
            &conf_level_series,
            &n_bootstrap_series,
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Output dtype for TOST equivalence tests (all ten `tost_*` expressions).
///
/// Appended in 0.11.0: the two one-sided tests (`lower_statistic`, `lower_p_value` for
/// H0: effect <= bound_lower; `upper_statistic`, `upper_p_value` for H0: effect >=
/// bound_upper) and `df` (NaN for the tests without degrees of freedom).
pub fn tost_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("estimate".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
        Field::new("bound_lower".into(), DataType::Float64),
        Field::new("bound_upper".into(), DataType::Float64),
        Field::new("tost_p_value".into(), DataType::Float64),
        Field::new("equivalent".into(), DataType::Boolean),
        Field::new("alpha".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
        // Appended in 0.11.0
        Field::new("lower_statistic".into(), DataType::Float64),
        Field::new("lower_p_value".into(), DataType::Float64),
        Field::new("upper_statistic".into(), DataType::Float64),
        Field::new("upper_p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
    ];
    Ok(Field::new("tost".into(), DataType::Struct(fields)))
}

/// Output dtype for correlation tests
pub fn correlation_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("estimate".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
    ];
    Ok(Field::new("correlation".into(), DataType::Struct(fields)))
}

/// Output dtype for proportion tests
pub fn proportion_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("estimate".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
    ];
    Ok(Field::new("proportion".into(), DataType::Struct(fields)))
}

/// Output dtype for chi-square tests
pub fn chisq_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
    ];
    Ok(Field::new("chisq".into(), DataType::Struct(fields)))
}

/// `List(List(Float64))` dtype (a row-major matrix, outer index = row).
fn list_list_f64_dtype() -> DataType {
    DataType::List(Box::new(DataType::List(Box::new(DataType::Float64))))
}

/// Output dtype of `chisq_test`: the chi-square fields followed by `expected` and
/// `residuals` (Pearson residuals `(o - e) / sqrt(e)`, not continuity corrected), both
/// `List(List(Float64))` matrices with one inner list per table row. The two matrices
/// were appended in 0.11.0.
pub fn chisq_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
        Field::new("expected".into(), list_list_f64_dtype()),
        Field::new("residuals".into(), list_list_f64_dtype()),
    ];
    Ok(Field::new("chisq".into(), DataType::Struct(fields)))
}

/// Output dtype of `chisq_goodness_of_fit`: the chi-square fields followed by the
/// expected counts and Pearson residuals per category (`List(Float64)`, appended in
/// 0.11.0).
pub fn chisq_gof_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
        Field::new(
            "expected".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "residuals".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("chisq".into(), DataType::Struct(fields)))
}

/// Output dtype of `g_test`: the chi-square fields followed by the `expected` counts
/// matrix (`List(List(Float64))`, appended in 0.11.0).
pub fn g_test_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
        Field::new("expected".into(), list_list_f64_dtype()),
    ];
    Ok(Field::new("chisq".into(), DataType::Struct(fields)))
}

/// Output dtype for association measures (`cohen_kappa`, `cramers_v`,
/// `phi_coefficient`, `contingency_coef`).
///
/// `statistic` is the z statistic of the test (NaN when upstream provides none);
/// before 0.11.0 it held the standard error, which moved to `se`. `se`, `ci_lower`
/// and `ci_upper` were appended in 0.11.0 (NaN where upstream provides none).
pub fn association_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("estimate".into(), DataType::Float64),
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("se".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
    ];
    Ok(Field::new("association".into(), DataType::Struct(fields)))
}

/// Output dtype for one-way ANOVA (Fisher and Welch).
///
/// Welch variant returns NaN for ss_between, ss_within, ms_between, ms_within, eta_squared,
/// grand_mean and ss_total. `group_sizes` (List(u32)) and `group_means` (List(f64)) are in
/// group-argument order; they and `grand_mean`, `ss_total` were appended in 0.11.0.
pub fn one_way_anova_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("df_between".into(), DataType::Float64),
        Field::new("df_within".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("ss_between".into(), DataType::Float64),
        Field::new("ss_within".into(), DataType::Float64),
        Field::new("ms_between".into(), DataType::Float64),
        Field::new("ms_within".into(), DataType::Float64),
        Field::new("eta_squared".into(), DataType::Float64),
        Field::new("n_groups".into(), DataType::UInt32),
        // Appended in 0.11.0
        Field::new(
            "group_sizes".into(),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        Field::new(
            "group_means".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new("grand_mean".into(), DataType::Float64),
        Field::new("ss_total".into(), DataType::Float64),
    ];
    Ok(Field::new("one_way_anova".into(), DataType::Struct(fields)))
}

/// Output dtype for two-way ANOVA.
///
/// Flattens AnovaTableRow structs one level deep with prefixed field names. Appended in
/// 0.11.0: `levels_a`, `levels_b` (u32), the total row (`total_ss`, `total_df`,
/// `total_ms`), `cell_means` (List(List(f64)), outer = factor A level, inner = factor B
/// level) and `marginal_means_a` / `marginal_means_b` (List(f64), by level).
pub fn two_way_anova_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        // Factor A main effect
        Field::new("a_ss".into(), DataType::Float64),
        Field::new("a_df".into(), DataType::Float64),
        Field::new("a_ms".into(), DataType::Float64),
        Field::new("a_f".into(), DataType::Float64),
        Field::new("a_p_value".into(), DataType::Float64),
        // Factor B main effect
        Field::new("b_ss".into(), DataType::Float64),
        Field::new("b_df".into(), DataType::Float64),
        Field::new("b_ms".into(), DataType::Float64),
        Field::new("b_f".into(), DataType::Float64),
        Field::new("b_p_value".into(), DataType::Float64),
        // A×B interaction
        Field::new("ab_ss".into(), DataType::Float64),
        Field::new("ab_df".into(), DataType::Float64),
        Field::new("ab_ms".into(), DataType::Float64),
        Field::new("ab_f".into(), DataType::Float64),
        Field::new("ab_p_value".into(), DataType::Float64),
        // Residual
        Field::new("residual_ss".into(), DataType::Float64),
        Field::new("residual_df".into(), DataType::Float64),
        Field::new("residual_ms".into(), DataType::Float64),
        // Summary
        Field::new("grand_mean".into(), DataType::Float64),
        Field::new("n".into(), DataType::UInt32),
        // Appended in 0.11.0
        Field::new("levels_a".into(), DataType::UInt32),
        Field::new("levels_b".into(), DataType::UInt32),
        Field::new("total_ss".into(), DataType::Float64),
        Field::new("total_df".into(), DataType::Float64),
        Field::new("total_ms".into(), DataType::Float64),
        Field::new(
            "cell_means".into(),
            DataType::List(Box::new(DataType::List(Box::new(DataType::Float64)))),
        ),
        Field::new(
            "marginal_means_a".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "marginal_means_b".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("two_way_anova".into(), DataType::Struct(fields)))
}

/// Output dtype for repeated-measures ANOVA.
///
/// Flattens within-subjects, error, sphericity, and correction structs. Appended in
/// 0.11.0: the subjects row (`subjects_ss`, `subjects_df`, `subjects_ms`), Mauchly's
/// `mauchly_chi_square` / `mauchly_df`, the corrected dfs (`gg_df_num`, `gg_df_den`,
/// `hf_df_num`, `hf_df_den`) and `condition_means` / `subject_means` (List(f64)).
pub fn repeated_measures_anova_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        // Within-subjects (condition) effect
        Field::new("ws_f".into(), DataType::Float64),
        Field::new("ws_df".into(), DataType::Float64),
        Field::new("ws_ss".into(), DataType::Float64),
        Field::new("ws_ms".into(), DataType::Float64),
        Field::new("ws_p_value".into(), DataType::Float64),
        // Error term
        Field::new("error_df".into(), DataType::Float64),
        Field::new("error_ss".into(), DataType::Float64),
        Field::new("error_ms".into(), DataType::Float64),
        // Mauchly's sphericity test (NaN if k < 3 or compute_sphericity=false)
        Field::new("mauchly_w".into(), DataType::Float64),
        Field::new("mauchly_p_value".into(), DataType::Float64),
        // Greenhouse-Geisser correction (NaN if k < 3)
        Field::new("gg_epsilon".into(), DataType::Float64),
        Field::new("gg_p_value".into(), DataType::Float64),
        // Huynh-Feldt correction (NaN if k < 3)
        Field::new("hf_epsilon".into(), DataType::Float64),
        Field::new("hf_p_value".into(), DataType::Float64),
        // Summary
        Field::new("grand_mean".into(), DataType::Float64),
        // Appended in 0.11.0: subjects row
        Field::new("subjects_ss".into(), DataType::Float64),
        Field::new("subjects_df".into(), DataType::Float64),
        Field::new("subjects_ms".into(), DataType::Float64),
        // Mauchly chi-square approximation (NaN if not computed)
        Field::new("mauchly_chi_square".into(), DataType::Float64),
        Field::new("mauchly_df".into(), DataType::Float64),
        // Epsilon-corrected dfs (NaN if not computed)
        Field::new("gg_df_num".into(), DataType::Float64),
        Field::new("gg_df_den".into(), DataType::Float64),
        Field::new("hf_df_num".into(), DataType::Float64),
        Field::new("hf_df_den".into(), DataType::Float64),
        // Means by condition / subject code
        Field::new(
            "condition_means".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "subject_means".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new(
        "repeated_measures_anova".into(),
        DataType::Struct(fields),
    ))
}

/// Output dtype for ICC (intra-class correlation coefficient).
///
/// Replaces the all-NaN stub. Variable-type fields (icc_type enum, method String) are excluded.
pub fn icc_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("icc".into(), DataType::Float64),
        Field::new("f_value".into(), DataType::Float64),
        Field::new("df1".into(), DataType::Float64),
        Field::new("df2".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("ci_lower".into(), DataType::Float64),
        Field::new("ci_upper".into(), DataType::Float64),
        Field::new("n_subjects".into(), DataType::UInt32),
        Field::new("n_raters".into(), DataType::UInt32),
    ];
    Ok(Field::new("icc".into(), DataType::Struct(fields)))
}

/// Assemble a one-row struct Series named `name` from already-named one-row
/// field Series (any dtypes, including List).
pub fn struct_output(name: &str, fields: &[Series]) -> PolarsResult<Series> {
    StructChunked::from_series(name.into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Build a one-row struct Series of named Float64 fields.
pub fn f64_struct_output(name: &str, fields: &[(&str, f64)]) -> PolarsResult<Series> {
    let series: Vec<Series> = fields
        .iter()
        .map(|(n, v)| Series::new((*n).into(), &[*v]))
        .collect();
    struct_output(name, &series)
}

/// One-row `List(Float64)` field Series holding `v` (empty list for an empty `v`).
pub fn list_f64_field(name: &str, v: &[f64]) -> Series {
    Series::new(name.into(), [Series::new("".into(), v)])
}

/// One-row `List(UInt32)` field Series holding `v` (empty list for an empty `v`).
pub fn list_u32_field(name: &str, v: &[u32]) -> Series {
    Series::new(name.into(), [Series::new("".into(), v)])
}

/// One-row `List(List(Float64))` field Series holding the rows of `m` (outer index =
/// row). An empty `m` gives an empty outer list.
pub fn list_list_f64_field(name: &str, m: &[Vec<f64>]) -> Series {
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
