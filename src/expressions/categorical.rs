//! Categorical statistical test expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    binom_test_with_conf_level, chisq_goodness_of_fit, chisq_test, cohen_kappa, contingency_coef,
    cramers_v, fisher_exact_conditional, fisher_exact_with_conf_level, g_test, mcnemar_exact,
    mcnemar_test, phi_coefficient, prop_test_one_with_conf_level, prop_test_two_with_conf_level,
    Alternative,
};

#[cfg(feature = "python")]
use crate::expressions::output_types::{
    association_output_dtype, chisq_gof_output_dtype, chisq_output_dtype, chisq_test_output_dtype,
    fisher_output_dtype, g_test_output_dtype, proportion_output_dtype, stats_output_dtype,
};
use crate::expressions::output_types::{
    f64_struct_output, fisher_output, list_f64_field, list_list_f64_field, struct_output,
};

/// Read a trailing `conf_level` scalar input at `idx`, defaulting to 0.95 when
/// absent or null. This keeps older-arity callers (downstream rlib consumers
/// built against the previous input contract, before `conf_level` was added)
/// working: `inputs.get(idx)` returns `None` instead of panicking when the
/// caller did not supply the trailing input.
fn trailing_conf_level(inputs: &[Series], idx: usize) -> PolarsResult<f64> {
    match inputs.get(idx) {
        Some(s) => Ok(super::inputs::as_f64(s)?.get(0).unwrap_or(0.95)),
        None => Ok(0.95),
    }
}

/// Helper to parse alternative hypothesis
fn parse_alternative(s: &str) -> Alternative {
    match s.to_lowercase().as_str() {
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

/// Helper to create proportion output
fn proportion_output(
    estimate: f64,
    statistic: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
    n: u32,
    name: &str,
) -> PolarsResult<Series> {
    let estimate_s = Series::new("estimate".into(), &[estimate]);
    let statistic_s = Series::new("statistic".into(), &[statistic]);
    let p_value_s = Series::new("p_value".into(), &[p_value]);
    let ci_lower_s = Series::new("ci_lower".into(), &[ci_lower]);
    let ci_upper_s = Series::new("ci_upper".into(), &[ci_upper]);
    let n_s = Series::new("n".into(), &[n]);

    let df = StructChunked::from_series(
        name.into(),
        1,
        [
            &estimate_s,
            &statistic_s,
            &p_value_s,
            &ci_lower_s,
            &ci_upper_s,
            &n_s,
        ]
        .into_iter(),
    )?;
    Ok(df.into_series())
}

/// Helper to create chi-square output
fn chisq_output(statistic: f64, p_value: f64, df: f64, n: u32, name: &str) -> PolarsResult<Series> {
    let statistic_s = Series::new("statistic".into(), &[statistic]);
    let p_value_s = Series::new("p_value".into(), &[p_value]);
    let df_s = Series::new("df".into(), &[df]);
    let n_s = Series::new("n".into(), &[n]);

    let result = StructChunked::from_series(
        name.into(),
        1,
        [&statistic_s, &p_value_s, &df_s, &n_s].into_iter(),
    )?;
    Ok(result.into_series())
}

/// Chi-square output with trailing matrix fields: `chisq_output`'s four fields
/// followed by each `(name, matrix)` as a `List(List(Float64))` field.
fn chisq_matrix_output(
    statistic: f64,
    p_value: f64,
    df: f64,
    n: u32,
    matrices: &[(&str, &[Vec<f64>])],
    name: &str,
) -> PolarsResult<Series> {
    let mut fields = vec![
        Series::new("statistic".into(), &[statistic]),
        Series::new("p_value".into(), &[p_value]),
        Series::new("df".into(), &[df]),
        Series::new("n".into(), &[n]),
    ];
    for (field, m) in matrices {
        fields.push(list_list_f64_field(field, m));
    }
    struct_output(name, &fields)
}

/// Association-measure output: `estimate`, `statistic` (the z statistic), `p_value`,
/// `se`, `ci_lower`, `ci_upper`. Missing upstream values are NaN.
fn association_output(
    estimate: f64,
    statistic: f64,
    p_value: f64,
    se: f64,
    ci: (f64, f64),
    name: &str,
) -> PolarsResult<Series> {
    f64_struct_output(
        name,
        &[
            ("estimate", estimate),
            ("statistic", statistic),
            ("p_value", p_value),
            ("se", se),
            ("ci_lower", ci.0),
            ("ci_upper", ci.1),
        ],
    )
}

/// `association_output` from an upstream `AssociationResult`. Upstream has no test
/// statistic or p-value for these measures (both NaN); `se` and the CI are NaN when
/// upstream gives none.
fn association_result_output(
    r: Option<&anofox_statistics::AssociationResult>,
    name: &str,
) -> PolarsResult<Series> {
    let nan = f64::NAN;
    match r {
        Some(r) => association_output(
            r.estimate,
            nan,
            nan,
            r.se.unwrap_or(nan),
            (
                r.conf_int_lower.unwrap_or(nan),
                r.conf_int_upper.unwrap_or(nan),
            ),
            name,
        ),
        None => association_output(nan, nan, nan, nan, (nan, nan), name),
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_binom_test` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `u32` literal: `successes`.
/// - `inputs[1]` — `u32` literal: `n`.
/// - `inputs[2]` — `f64` literal: `p0`.
/// - `inputs[3]` — `String` literal: `alternative`.
/// - `inputs[4]` — `f64` literal, optional (trailing): `conf_level`, default 0.95 when
///   absent (keeps the previous-arity contract working for existing rlib callers).
pub fn binom_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let successes = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let n = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let p0 = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.5);
    let alt_str = inputs[3].str()?.get(0).unwrap_or("two-sided");
    let conf_level = trailing_conf_level(inputs, 4)?;

    let alternative = parse_alternative(alt_str);

    match binom_test_with_conf_level(successes, n, p0, alternative, conf_level) {
        Ok(result) => proportion_output(
            result.estimate,
            result.estimate, // For binom test, estimate is the test value
            result.p_value,
            result.conf_int_lower,
            result.conf_int_upper,
            n as u32,
            "binom_test",
        ),
        Err(_) => proportion_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0,
            "binom_test",
        ),
    }
}

/// Exact binomial test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=proportion_output_dtype)]
fn pl_binom_test(inputs: &[Series]) -> PolarsResult<Series> {
    binom_test_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_prop_test_one` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `u32` literal: `successes`.
/// - `inputs[1]` — `u32` literal: `n`.
/// - `inputs[2]` — `f64` literal: `p0`.
/// - `inputs[3]` — `String` literal: `alternative`.
/// - `inputs[4]` — `f64` literal, optional (trailing): `conf_level`, default 0.95.
pub fn prop_test_one_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let successes = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let n = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let p0 = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(0.5);
    let alt_str = inputs[3].str()?.get(0).unwrap_or("two-sided");
    let conf_level = trailing_conf_level(inputs, 4)?;

    let alternative = parse_alternative(alt_str);

    match prop_test_one_with_conf_level(successes, n, p0, alternative, conf_level) {
        Ok(result) => proportion_output(
            result.estimate[0],
            result.statistic,
            result.p_value,
            result.conf_int_lower,
            result.conf_int_upper,
            n as u32,
            "prop_test_one",
        ),
        Err(_) => proportion_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0,
            "prop_test_one",
        ),
    }
}

/// One-sample proportion test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=proportion_output_dtype)]
fn pl_prop_test_one(inputs: &[Series]) -> PolarsResult<Series> {
    prop_test_one_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_prop_test_two` expression shim.
///
/// # Input contract
/// - `inputs[0]` — `u32` literal: `successes1`.
/// - `inputs[1]` — `u32` literal: `n1`.
/// - `inputs[2]` — `u32` literal: `successes2`.
/// - `inputs[3]` — `u32` literal: `n2`.
/// - `inputs[4]` — `String` literal: `alternative`.
/// - `inputs[5]` — `bool` literal: `correction`.
/// - `inputs[6]` — `f64` literal, optional (trailing): `conf_level`, default 0.95.
pub fn prop_test_two_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let successes1 = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let n1 = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(1) as usize;
    let successes2 = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let n2 = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(1) as usize;
    let alt_str = inputs[4].str()?.get(0).unwrap_or("two-sided");
    let correction = inputs[5].bool()?.get(0).unwrap_or(false);
    let conf_level = trailing_conf_level(inputs, 6)?;

    let alternative = parse_alternative(alt_str);

    match prop_test_two_with_conf_level(
        [successes1, successes2],
        [n1, n2],
        alternative,
        correction,
        conf_level,
    ) {
        Ok(result) => {
            // Difference in proportions
            let estimate = result.estimate[0] - result.estimate[1];
            proportion_output(
                estimate,
                result.statistic,
                result.p_value,
                result.conf_int_lower,
                result.conf_int_upper,
                (n1 + n2) as u32,
                "prop_test_two",
            )
        }
        Err(_) => proportion_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0,
            "prop_test_two",
        ),
    }
}

/// Two-sample proportion test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=proportion_output_dtype)]
fn pl_prop_test_two(inputs: &[Series]) -> PolarsResult<Series> {
    prop_test_two_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_chisq_test` expression shim.
///
/// Returns `statistic`, `p_value`, `df`, `n`, then (since 0.11.0) the `expected`
/// counts and the Pearson `residuals` `(o - e) / sqrt(e)` as `List(List(Float64))`
/// matrices (one inner list per table row; residuals are never continuity corrected,
/// as R `chisq.test()$residuals`). On error the scalars are NaN and the lists empty.
pub fn chisq_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    // Expects a flattened contingency table with dimensions
    let data = super::inputs::as_u32(&inputs[0])?;
    let n_rows = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let n_cols = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(2) as usize;
    let correction = inputs[3].bool()?.get(0).unwrap_or(false);

    let data_vec: Vec<usize> = data.into_no_null_iter().map(|v| v as usize).collect();

    // Reshape to 2D
    let mut observed: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_rows {
        let mut row = Vec::new();
        for j in 0..n_cols {
            let idx = i * n_cols + j;
            if idx < data_vec.len() {
                row.push(data_vec[idx]);
            } else {
                row.push(0);
            }
        }
        observed.push(row);
    }

    match chisq_test(&observed, correction) {
        Ok(result) => {
            let total: usize = observed.iter().map(|r| r.iter().sum::<usize>()).sum();
            let residuals = result.residuals.unwrap_or_default();
            chisq_matrix_output(
                result.statistic,
                result.p_value,
                result.df,
                total as u32,
                &[("expected", &result.expected), ("residuals", &residuals)],
                "chisq_test",
            )
        }
        Err(_) => chisq_matrix_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0,
            &[("expected", &[]), ("residuals", &[])],
            "chisq_test",
        ),
    }
}

/// Chi-square test for contingency table
#[cfg(feature = "python")]
#[polars_expr(output_type_func=chisq_test_output_dtype)]
fn pl_chisq_test(inputs: &[Series]) -> PolarsResult<Series> {
    chisq_test_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_chisq_goodness_of_fit` expression shim.
///
/// Returns `statistic`, `p_value`, `df`, `n`, then (since 0.11.0) the `expected` counts
/// and the Pearson `residuals` per category as `List(Float64)`. On error the scalars
/// are NaN and the lists empty.
pub fn chisq_goodness_of_fit_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let observed = super::inputs::as_u32(&inputs[0])?;
    let has_expected = inputs[1].bool()?.get(0).unwrap_or(false);

    let observed_vec: Vec<usize> = observed.into_no_null_iter().map(|v| v as usize).collect();

    let expected_opt: Option<Vec<f64>> = if has_expected && inputs.len() > 2 {
        Some(
            super::inputs::as_f64(&inputs[2])?
                .into_no_null_iter()
                .collect(),
        )
    } else {
        None
    };

    let expected_slice = expected_opt.as_deref();

    let (stat, p, df, n, expected, residuals) =
        match chisq_goodness_of_fit(&observed_vec, expected_slice) {
            Ok(result) => {
                let total: usize = observed_vec.iter().sum();
                // Upstream stores the 1-D vectors as single-row matrices.
                let first = |m: Vec<Vec<f64>>| m.into_iter().next().unwrap_or_default();
                (
                    result.statistic,
                    result.p_value,
                    result.df,
                    total as u32,
                    first(result.expected),
                    first(result.residuals.unwrap_or_default()),
                )
            }
            Err(_) => (f64::NAN, f64::NAN, f64::NAN, 0, Vec::new(), Vec::new()),
        };
    struct_output(
        "chisq_gof",
        &[
            Series::new("statistic".into(), &[stat]),
            Series::new("p_value".into(), &[p]),
            Series::new("df".into(), &[df]),
            Series::new("n".into(), &[n]),
            list_f64_field("expected", &expected),
            list_f64_field("residuals", &residuals),
        ],
    )
}

/// Chi-square goodness-of-fit test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=chisq_gof_output_dtype)]
fn pl_chisq_goodness_of_fit(inputs: &[Series]) -> PolarsResult<Series> {
    chisq_goodness_of_fit_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_g_test` expression shim.
///
/// Returns `statistic`, `p_value`, `df`, `n`, then (since 0.11.0) the `expected` counts
/// as a `List(List(Float64))` matrix (one inner list per table row; empty on error).
pub fn g_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let data = super::inputs::as_u32(&inputs[0])?;
    let n_rows = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let n_cols = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(2) as usize;

    let data_vec: Vec<usize> = data.into_no_null_iter().map(|v| v as usize).collect();

    let mut observed: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_rows {
        let mut row = Vec::new();
        for j in 0..n_cols {
            let idx = i * n_cols + j;
            if idx < data_vec.len() {
                row.push(data_vec[idx]);
            } else {
                row.push(0);
            }
        }
        observed.push(row);
    }

    match g_test(&observed) {
        Ok(result) => {
            let total: usize = observed.iter().map(|r| r.iter().sum::<usize>()).sum();
            chisq_matrix_output(
                result.statistic,
                result.p_value,
                result.df,
                total as u32,
                &[("expected", &result.expected)],
                "g_test",
            )
        }
        Err(_) => chisq_matrix_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0,
            &[("expected", &[])],
            "g_test",
        ),
    }
}

/// G-test (likelihood ratio test)
#[cfg(feature = "python")]
#[polars_expr(output_type_func=g_test_output_dtype)]
fn pl_g_test(inputs: &[Series]) -> PolarsResult<Series> {
    g_test_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_fisher_exact` expression shim.
///
/// # Input contract
/// - `inputs[0..3]` — `u32` literals: `a`, `b`, `c`, `d` (2x2 table cells).
/// - `inputs[4]` — `String` literal: `alternative`.
/// - `inputs[5]` — `f64` literal, optional (trailing): `conf_level`, default 0.95.
///
/// Returns `statistic` (sample odds ratio `ad/bc`), `p_value`, and the Woolf
/// (logit) confidence interval `ci_lower`/`ci_upper` at `conf_level`.
pub fn fisher_exact_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let a = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let b = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let c = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let d = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;
    let alt_str = inputs[4].str()?.get(0).unwrap_or("two-sided");
    let conf_level = trailing_conf_level(inputs, 5)?;

    let table = [[a, b], [c, d]];
    let alternative = parse_alternative(alt_str);

    match fisher_exact_with_conf_level(&table, alternative, conf_level) {
        Ok(result) => fisher_output(
            result.odds_ratio,
            result.p_value,
            result.conf_int_lower,
            result.conf_int_upper,
            "fisher_exact",
        ),
        Err(_) => fisher_output(f64::NAN, f64::NAN, f64::NAN, f64::NAN, "fisher_exact"),
    }
}

/// Fisher's exact test for 2x2 tables
#[cfg(feature = "python")]
#[polars_expr(output_type_func=fisher_output_dtype)]
fn pl_fisher_exact(inputs: &[Series]) -> PolarsResult<Series> {
    fisher_exact_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_fisher_exact_conditional`
/// expression shim.
///
/// # Input contract
/// - `inputs[0..3]` — `u32` literals: `a`, `b`, `c`, `d` (2x2 table cells).
/// - `inputs[4]` — `String` literal: `alternative`.
/// - `inputs[5]` — `f64` literal, optional (trailing): `conf_level`, default 0.95.
///
/// Returns `statistic` (conditional MLE odds ratio), `p_value` (identical to
/// [`fisher_exact_fit`]), and the exact conditional confidence interval
/// `ci_lower`/`ci_upper` (one-sided for one-sided `alternative`, matching R's
/// `fisher.test`).
pub fn fisher_exact_conditional_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let a = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let b = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let c = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let d = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;
    let alt_str = inputs[4].str()?.get(0).unwrap_or("two-sided");
    let conf_level = trailing_conf_level(inputs, 5)?;

    let table = [[a, b], [c, d]];
    let alternative = parse_alternative(alt_str);

    match fisher_exact_conditional(&table, alternative, conf_level) {
        Ok(result) => fisher_output(
            result.odds_ratio,
            result.p_value,
            result.conf_int_lower,
            result.conf_int_upper,
            "fisher_exact_conditional",
        ),
        Err(_) => fisher_output(
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            "fisher_exact_conditional",
        ),
    }
}

/// Fisher's exact test for 2x2 tables with R `fisher.test` semantics (conditional
/// maximum-likelihood odds ratio and exact conditional confidence interval).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=fisher_output_dtype)]
fn pl_fisher_exact_conditional(inputs: &[Series]) -> PolarsResult<Series> {
    fisher_exact_conditional_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_mcnemar_test` expression shim.
pub fn mcnemar_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let a = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let b = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let c = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let d = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;
    let correction = inputs[4].bool()?.get(0).unwrap_or(false);

    let table = [[a, b], [c, d]];

    match mcnemar_test(&table, correction) {
        Ok(result) => {
            let total = (a + b + c + d) as u32;
            chisq_output(result.statistic, result.p_value, 1.0, total, "mcnemar_test")
        }
        Err(_) => chisq_output(f64::NAN, f64::NAN, f64::NAN, 0, "mcnemar_test"),
    }
}

/// McNemar's test for paired proportions
#[cfg(feature = "python")]
#[polars_expr(output_type_func=chisq_output_dtype)]
fn pl_mcnemar_test(inputs: &[Series]) -> PolarsResult<Series> {
    mcnemar_test_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_mcnemar_exact` expression shim.
pub fn mcnemar_exact_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let a = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let b = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let c = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let d = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;

    let table = [[a, b], [c, d]];

    match mcnemar_exact(&table) {
        Ok(result) => {
            // Use b and c as the discordant cells statistic
            let stat_series = Series::new("statistic".into(), vec![(result.b + result.c) as f64]);
            let pval_series = Series::new("p_value".into(), vec![result.p_value]);

            StructChunked::from_series(
                "mcnemar_exact".into(),
                1,
                [&stat_series, &pval_series].into_iter(),
            )
            .map(|ca| ca.into_series())
        }
        Err(_) => {
            let stat_series = Series::new("statistic".into(), vec![f64::NAN]);
            let pval_series = Series::new("p_value".into(), vec![f64::NAN]);

            StructChunked::from_series(
                "mcnemar_exact".into(),
                1,
                [&stat_series, &pval_series].into_iter(),
            )
            .map(|ca| ca.into_series())
        }
    }
}

/// McNemar's exact test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_mcnemar_exact(inputs: &[Series]) -> PolarsResult<Series> {
    mcnemar_exact_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cohen_kappa` expression shim.
///
/// Returns `estimate` (kappa), `statistic` (z = kappa / se), `p_value` (two-sided
/// normal), `se`, and the 95% Wald interval `ci_lower` / `ci_upper`
/// (`kappa -/+ qnorm(0.975) * se`), all from upstream `KappaResult`. Before 0.11.0
/// `statistic` held the SE.
pub fn cohen_kappa_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let data = super::inputs::as_u32(&inputs[0])?;
    let n_categories = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let weighted = inputs[2].bool()?.get(0).unwrap_or(false);

    let data_vec: Vec<usize> = data.into_no_null_iter().map(|v| v as usize).collect();

    // Build confusion matrix
    let mut matrix: Vec<Vec<usize>> = vec![vec![0; n_categories]; n_categories];
    for (idx, &value) in data_vec.iter().enumerate() {
        let i = idx / n_categories;
        let j = idx % n_categories;
        if i < n_categories && j < n_categories {
            matrix[i][j] = value;
        }
    }

    match cohen_kappa(&matrix, weighted) {
        Ok(r) => association_output(
            r.kappa,
            r.z,
            r.p_value,
            r.se,
            (r.conf_int_lower, r.conf_int_upper),
            "cohen_kappa",
        ),
        Err(_) => {
            let nan = f64::NAN;
            association_output(nan, nan, nan, nan, (nan, nan), "cohen_kappa")
        }
    }
}

/// Cohen's Kappa for inter-rater agreement
#[cfg(feature = "python")]
#[polars_expr(output_type_func=association_output_dtype)]
fn pl_cohen_kappa(inputs: &[Series]) -> PolarsResult<Series> {
    cohen_kappa_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_cramers_v` expression shim.
///
/// Returns `estimate` (Cramér's V). Upstream gives no test statistic, p-value, SE or
/// confidence interval for it, so `statistic`, `p_value`, `se`, `ci_lower` and
/// `ci_upper` are NaN.
pub fn cramers_v_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let data = super::inputs::as_u32(&inputs[0])?;
    let n_rows = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let n_cols = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(2) as usize;

    let data_vec: Vec<usize> = data.into_no_null_iter().map(|v| v as usize).collect();

    let mut observed: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_rows {
        let mut row = Vec::new();
        for j in 0..n_cols {
            let idx = i * n_cols + j;
            if idx < data_vec.len() {
                row.push(data_vec[idx]);
            } else {
                row.push(0);
            }
        }
        observed.push(row);
    }

    association_result_output(cramers_v(&observed).ok().as_ref(), "cramers_v")
}

/// Cramér's V for association strength
#[cfg(feature = "python")]
#[polars_expr(output_type_func=association_output_dtype)]
fn pl_cramers_v(inputs: &[Series]) -> PolarsResult<Series> {
    cramers_v_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_phi_coefficient` expression shim.
///
/// Returns `estimate` (the phi coefficient). Upstream gives no test statistic, p-value, SE or
/// confidence interval for it, so `statistic`, `p_value`, `se`, `ci_lower` and
/// `ci_upper` are NaN.
pub fn phi_coefficient_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let a = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let b = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(0) as usize;
    let c = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(0) as usize;
    let d = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(0) as usize;

    let table = [[a, b], [c, d]];

    association_result_output(phi_coefficient(&table).ok().as_ref(), "phi")
}

/// Phi coefficient for 2x2 tables
#[cfg(feature = "python")]
#[polars_expr(output_type_func=association_output_dtype)]
fn pl_phi_coefficient(inputs: &[Series]) -> PolarsResult<Series> {
    phi_coefficient_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_contingency_coef` expression shim.
///
/// Returns `estimate` (the contingency coefficient). Upstream gives no test statistic, p-value, SE or
/// confidence interval for it, so `statistic`, `p_value`, `se`, `ci_lower` and
/// `ci_upper` are NaN.
pub fn contingency_coef_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let data = super::inputs::as_u32(&inputs[0])?;
    let n_rows = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(2) as usize;
    let n_cols = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(2) as usize;

    let data_vec: Vec<usize> = data.into_no_null_iter().map(|v| v as usize).collect();

    let mut observed: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_rows {
        let mut row = Vec::new();
        for j in 0..n_cols {
            let idx = i * n_cols + j;
            if idx < data_vec.len() {
                row.push(data_vec[idx]);
            } else {
                row.push(0);
            }
        }
        observed.push(row);
    }

    association_result_output(
        contingency_coef(&observed).ok().as_ref(),
        "contingency_coef",
    )
}

/// Contingency coefficient
#[cfg(feature = "python")]
#[polars_expr(output_type_func=association_output_dtype)]
fn pl_contingency_coef(inputs: &[Series]) -> PolarsResult<Series> {
    contingency_coef_fit(inputs)
}
