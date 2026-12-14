//! Correlation test expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    distance_cor_test, icc, kendall, partial_cor, pearson, semi_partial_cor, spearman,
    CorrelationResult, ICCType, KendallVariant,
};

#[cfg(feature = "python")]
use crate::expressions::output_types::{correlation_output_dtype, icc_output_dtype};

/// Helper to create correlation output
fn correlation_output(result: &CorrelationResult, name: &str) -> PolarsResult<Series> {
    let estimate = Series::new("estimate".into(), &[result.estimate]);
    let statistic = Series::new("statistic".into(), &[result.statistic]);
    let p_value = Series::new("p_value".into(), &[result.p_value]);
    let ci_lower = Series::new(
        "ci_lower".into(),
        &[result
            .conf_int
            .as_ref()
            .map(|ci| ci.lower)
            .unwrap_or(f64::NAN)],
    );
    let ci_upper = Series::new(
        "ci_upper".into(),
        &[result
            .conf_int
            .as_ref()
            .map(|ci| ci.upper)
            .unwrap_or(f64::NAN)],
    );
    let n = Series::new("n".into(), &[result.n as u32]);

    let df = StructChunked::from_series(
        name.into(),
        1,
        [&estimate, &statistic, &p_value, &ci_lower, &ci_upper, &n].into_iter(),
    )?;
    Ok(df.into_series())
}

/// Helper to create error correlation output
fn correlation_error_output(name: &str) -> PolarsResult<Series> {
    let estimate = Series::new("estimate".into(), &[f64::NAN]);
    let statistic = Series::new("statistic".into(), &[f64::NAN]);
    let p_value = Series::new("p_value".into(), &[f64::NAN]);
    let ci_lower = Series::new("ci_lower".into(), &[f64::NAN]);
    let ci_upper = Series::new("ci_upper".into(), &[f64::NAN]);
    let n = Series::new("n".into(), &[0u32]);

    let df = StructChunked::from_series(
        name.into(),
        1,
        [&estimate, &statistic, &p_value, &ci_lower, &ci_upper, &n].into_iter(),
    )?;
    Ok(df.into_series())
}

/// Public Rust-callable variant. Same input contract as the `pl_pearson` expression shim.
pub fn pearson_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let conf_level = super::inputs::as_f64(&inputs[2])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    match pearson(&x_vec, &y_vec, conf_level) {
        Ok(result) => correlation_output(&result, "pearson"),
        Err(_) => correlation_error_output("pearson"),
    }
}

/// Pearson correlation coefficient
#[cfg(feature = "python")]
#[polars_expr(output_type_func=correlation_output_dtype)]
fn pl_pearson(inputs: &[Series]) -> PolarsResult<Series> {
    pearson_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_spearman` expression shim.
pub fn spearman_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let conf_level = super::inputs::as_f64(&inputs[2])?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    match spearman(&x_vec, &y_vec, conf_level) {
        Ok(result) => correlation_output(&result, "spearman"),
        Err(_) => correlation_error_output("spearman"),
    }
}

/// Spearman rank correlation coefficient
#[cfg(feature = "python")]
#[polars_expr(output_type_func=correlation_output_dtype)]
fn pl_spearman(inputs: &[Series]) -> PolarsResult<Series> {
    spearman_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_kendall` expression shim.
pub fn kendall_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let variant_str = inputs[2].str()?.get(0).unwrap_or("b");

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let variant = match variant_str.to_lowercase().as_str() {
        "a" => KendallVariant::TauA,
        "c" => KendallVariant::TauC,
        _ => KendallVariant::TauB,
    };

    match kendall(&x_vec, &y_vec, variant) {
        Ok(result) => correlation_output(&result, "kendall"),
        Err(_) => correlation_error_output("kendall"),
    }
}

/// Kendall's tau correlation coefficient
#[cfg(feature = "python")]
#[polars_expr(output_type_func=correlation_output_dtype)]
fn pl_kendall(inputs: &[Series]) -> PolarsResult<Series> {
    kendall_fit(inputs)
}

/// Output dtype of `distance_cor`: the correlation struct{estimate, statistic, p_value,
/// ci_lower, ci_upper, n} followed by `dcov`, `dvar_x`, `dvar_y` (f64, appended in
/// 0.11.0).
#[cfg(feature = "python")]
fn distance_cor_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let base = correlation_output_dtype(input_fields)?;
    let mut fields = match base.dtype() {
        DataType::Struct(f) => f.clone(),
        _ => unreachable!("correlation_output_dtype returns a struct"),
    };
    for name in ["dcov", "dvar_x", "dvar_y"] {
        fields.push(Field::new(name.into(), DataType::Float64));
    }
    Ok(Field::new("distance_cor".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_distance_cor` expression shim.
///
/// # Input contract
/// `inputs[0]`: x (f64). `inputs[1]`: y (f64, row-aligned with x). `inputs[2]`:
/// n_permutations (u32). `inputs[3]`: seed (u64; null = fixed default seed).
///
/// Returns struct{estimate, statistic, p_value, ci_lower, ci_upper, n, dcov, dvar_x,
/// dvar_y} (R `energy::dcor.test`): `estimate` is dCor, `statistic` is `n * dCov^2`,
/// and `dcov`, `dvar_x`, `dvar_y` are the V-statistic distance covariance and
/// variances (square roots, as R `energy::dcov(x, y)`, `dcov(x, x)`, `dcov(y, y)`).
/// `p_value` is the permutation p-value `(1 + #{perm >= obs}) / (1 + R)`; with
/// `n_permutations = 0` it is exactly 1.0, which is no test result. `ci_lower` and
/// `ci_upper` are always NaN (no CI is computed). All NaN (`n = 0`) on error.
pub fn distance_cor_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let n_permutations = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[3].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let (dcor, statistic, p_value, n, dcov, dvar_x, dvar_y) =
        match distance_cor_test(&x_vec, &y_vec, n_permutations, seed) {
            Ok(r) => (
                r.dcor,
                r.statistic,
                r.p_value.unwrap_or(f64::NAN),
                r.n as u32,
                r.dcov,
                r.dvar_x,
                r.dvar_y,
            ),
            Err(_) => (
                f64::NAN,
                f64::NAN,
                f64::NAN,
                0u32,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ),
        };

    let fields = [
        Series::new("estimate".into(), &[dcor]),
        Series::new("statistic".into(), &[statistic]),
        Series::new("p_value".into(), &[p_value]),
        Series::new("ci_lower".into(), &[f64::NAN]),
        Series::new("ci_upper".into(), &[f64::NAN]),
        Series::new("n".into(), &[n]),
        Series::new("dcov".into(), &[dcov]),
        Series::new("dvar_x".into(), &[dvar_x]),
        Series::new("dvar_y".into(), &[dvar_y]),
    ];
    let df = StructChunked::from_series("distance_cor".into(), 1, fields.iter())?;
    Ok(df.into_series())
}

/// Distance correlation test
#[cfg(feature = "python")]
#[polars_expr(output_type_func=distance_cor_output_dtype)]
fn pl_distance_cor(inputs: &[Series]) -> PolarsResult<Series> {
    distance_cor_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_partial_cor` expression shim.
pub fn partial_cor_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    // Covariates are passed as separate series after x and y
    let n_covariates = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(1) as usize;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    // Collect covariates
    let mut covariates: Vec<Vec<f64>> = Vec::new();
    for i in 0..n_covariates {
        if let Some(cov_series) = inputs.get(3 + i) {
            let cov = super::inputs::as_f64(cov_series)?;
            covariates.push(cov.into_no_null_iter().collect());
        }
    }

    if covariates.is_empty() {
        return correlation_error_output("partial_cor");
    }

    // Convert to slice of slices for the API
    let cov_refs: Vec<&[f64]> = covariates.iter().map(|v| v.as_slice()).collect();

    match partial_cor(&x_vec, &y_vec, &cov_refs) {
        Ok(result) => {
            let estimate = Series::new("estimate".into(), &[result.estimate]);
            let statistic = Series::new("statistic".into(), &[result.statistic]);
            let p_value = Series::new("p_value".into(), &[result.p_value]);
            let ci_lower = Series::new("ci_lower".into(), &[f64::NAN]);
            let ci_upper = Series::new("ci_upper".into(), &[f64::NAN]);
            let n = Series::new("n".into(), &[result.n as u32]);

            let df = StructChunked::from_series(
                "partial_cor".into(),
                1,
                [&estimate, &statistic, &p_value, &ci_lower, &ci_upper, &n].into_iter(),
            )?;
            Ok(df.into_series())
        }
        Err(_) => correlation_error_output("partial_cor"),
    }
}

/// Partial correlation
#[cfg(feature = "python")]
#[polars_expr(output_type_func=correlation_output_dtype)]
fn pl_partial_cor(inputs: &[Series]) -> PolarsResult<Series> {
    partial_cor_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_semi_partial_cor` expression shim.
pub fn semi_partial_cor_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let n_covariates = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(1) as usize;

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let mut covariates: Vec<Vec<f64>> = Vec::new();
    for i in 0..n_covariates {
        if let Some(cov_series) = inputs.get(3 + i) {
            let cov = super::inputs::as_f64(cov_series)?;
            covariates.push(cov.into_no_null_iter().collect());
        }
    }

    if covariates.is_empty() {
        return correlation_error_output("semi_partial_cor");
    }

    let cov_refs: Vec<&[f64]> = covariates.iter().map(|v| v.as_slice()).collect();

    match semi_partial_cor(&x_vec, &y_vec, &cov_refs) {
        Ok(result) => {
            let estimate = Series::new("estimate".into(), &[result.estimate]);
            let statistic = Series::new("statistic".into(), &[result.statistic]);
            let p_value = Series::new("p_value".into(), &[result.p_value]);
            let ci_lower = Series::new("ci_lower".into(), &[f64::NAN]);
            let ci_upper = Series::new("ci_upper".into(), &[f64::NAN]);
            let n = Series::new("n".into(), &[result.n as u32]);

            let df = StructChunked::from_series(
                "semi_partial_cor".into(),
                1,
                [&estimate, &statistic, &p_value, &ci_lower, &ci_upper, &n].into_iter(),
            )?;
            Ok(df.into_series())
        }
        Err(_) => correlation_error_output("semi_partial_cor"),
    }
}

/// Semi-partial correlation
#[cfg(feature = "python")]
#[polars_expr(output_type_func=correlation_output_dtype)]
fn pl_semi_partial_cor(inputs: &[Series]) -> PolarsResult<Series> {
    semi_partial_cor_fit(inputs)
}

/// Parse an ICC type string into an `ICCType` variant.
///
/// Unknown strings fall back to `ICCType::ICC2` (the crate default).
fn parse_icc_type(s: &str) -> ICCType {
    match s.to_lowercase().as_str() {
        "icc1" => ICCType::ICC1,
        "icc3" => ICCType::ICC3,
        "icc1k" => ICCType::ICC1k,
        "icc2k" => ICCType::ICC2k,
        "icc3k" => ICCType::ICC3k,
        _ => ICCType::ICC2,
    }
}

/// Return an all-NaN ICC output struct matching `icc_output_dtype`.
fn icc_error_output() -> PolarsResult<Series> {
    let icc_val = Series::new("icc".into(), &[f64::NAN]);
    let f_value = Series::new("f_value".into(), &[f64::NAN]);
    let df1 = Series::new("df1".into(), &[f64::NAN]);
    let df2 = Series::new("df2".into(), &[f64::NAN]);
    let p_value = Series::new("p_value".into(), &[f64::NAN]);
    let ci_lower = Series::new("ci_lower".into(), &[f64::NAN]);
    let ci_upper = Series::new("ci_upper".into(), &[f64::NAN]);
    let n_subjects = Series::new("n_subjects".into(), &[0u32]);
    let n_raters = Series::new("n_raters".into(), &[0u32]);

    let df = StructChunked::from_series(
        "icc".into(),
        1,
        [
            &icc_val,
            &f_value,
            &df1,
            &df2,
            &p_value,
            &ci_lower,
            &ci_upper,
            &n_subjects,
            &n_raters,
        ]
        .into_iter(),
    )?;
    Ok(df.into_series())
}

/// Public Rust-callable variant. Same input contract as the `pl_icc` expression shim.
///
/// Input contract:
/// - `inputs[0]`: UInt32 literal — number of rater columns
/// - `inputs[1]`: String literal — ICC type ("icc1", "icc2", "icc3", "icc1k", "icc2k", "icc3k")
/// - `inputs[2..2+n_raters]`: one f64 Series per rater column (rows = subjects)
pub fn icc_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let n_raters = super::inputs::as_u32(&inputs[0])?.get(0).unwrap_or(0) as usize;
    let icc_type_str = inputs[1].str()?.get(0).unwrap_or("icc2");
    let icc_type = parse_icc_type(icc_type_str);

    // Collect one Vec<f64> per rater column; matrix[rater][subject]
    let mut matrix: Vec<Vec<f64>> = Vec::new();
    for i in 0..n_raters {
        if let Some(rater_series) = inputs.get(2 + i) {
            let col: Vec<f64> = super::inputs::as_f64(rater_series)?
                .into_no_null_iter()
                .collect();
            matrix.push(col);
        }
    }

    // Guard against empty or single-rater input
    if matrix.is_empty() || matrix[0].is_empty() {
        return icc_error_output();
    }

    let n_subjects = matrix[0].len();

    // Defensive guard before the transpose indexes matrix[r][s]: every rater column
    // must be present (a missing inputs.get(2+i) would leave matrix shorter than
    // n_raters) and rectangular (equal length). A ragged/short matrix would panic on
    // the raw index below (WR-01). The Python builder already enforces this, but the
    // Rust entry point must not panic on a malformed call.
    if matrix.len() != n_raters || matrix.iter().any(|col| col.len() != n_subjects) {
        return icc_error_output();
    }

    // Transpose: icc() expects data[subject][rater]
    let data: Vec<Vec<f64>> = (0..n_subjects)
        .map(|s| (0..n_raters).map(|r| matrix[r][s]).collect())
        .collect();

    match icc(&data, icc_type) {
        Ok(r) => {
            let icc_val = Series::new("icc".into(), &[r.icc]);
            let f_value = Series::new("f_value".into(), &[r.f_value]);
            let df1 = Series::new("df1".into(), &[r.df1]);
            let df2 = Series::new("df2".into(), &[r.df2]);
            let p_value = Series::new("p_value".into(), &[r.p_value]);
            let ci_lower = Series::new("ci_lower".into(), &[r.conf_int_lower]);
            let ci_upper = Series::new("ci_upper".into(), &[r.conf_int_upper]);
            let n_subjects_s = Series::new("n_subjects".into(), &[r.n_subjects as u32]);
            let n_raters_s = Series::new("n_raters".into(), &[r.n_raters as u32]);

            let df = StructChunked::from_series(
                "icc".into(),
                1,
                [
                    &icc_val,
                    &f_value,
                    &df1,
                    &df2,
                    &p_value,
                    &ci_lower,
                    &ci_upper,
                    &n_subjects_s,
                    &n_raters_s,
                ]
                .into_iter(),
            )?;
            Ok(df.into_series())
        }
        Err(_) => icc_error_output(),
    }
}

/// Intraclass correlation coefficient (ICC).
///
/// Computes the ICC for a subjects x raters matrix passed as multiple rater columns.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=icc_output_dtype)]
fn pl_icc(inputs: &[Series]) -> PolarsResult<Series> {
    icc_fit(inputs)
}
