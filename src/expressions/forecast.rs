//! Forecast comparison test expressions.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{
    clark_west, diebold_mariano, model_confidence_set, model_confidence_set_with_method,
    mspe_adjusted_spa, permutation_t_test, spa_test, Alternative, BootstrapMethod, LossFunction,
    MCSResult, MCSStatistic, StatError, VarEstimator,
};

use crate::expressions::output_types::generic_stats_output;
#[cfg(feature = "python")]
use crate::expressions::output_types::stats_output_dtype;

/// Helper to parse loss function from string
fn parse_loss_function(s: &str) -> LossFunction {
    match s.to_lowercase().as_str() {
        "absolute" | "ae" | "mae" => LossFunction::AbsoluteError,
        _ => LossFunction::SquaredError,
    }
}

/// Helper to parse alternative hypothesis from string
fn parse_alternative(s: &str) -> Alternative {
    match s.to_lowercase().as_str() {
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

/// Helper to parse variance estimator from string
fn parse_var_estimator(s: &str) -> VarEstimator {
    match s.to_lowercase().as_str() {
        "bartlett" => VarEstimator::Bartlett,
        _ => VarEstimator::Acf,
    }
}

/// Public Rust-callable variant. Same input contract as the `pl_diebold_mariano` expression shim.
pub fn diebold_mariano_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let e1 = super::inputs::as_f64(&inputs[0])?;
    let e2 = super::inputs::as_f64(&inputs[1])?;
    let loss_str = inputs[2].str()?.get(0).unwrap_or("squared");
    let h = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(1) as usize;
    let alt_str = inputs[4].str()?.get(0).unwrap_or("two-sided");
    let var_est_str = inputs[5].str()?.get(0).unwrap_or("acf");

    let e1_vec: Vec<f64> = e1.into_no_null_iter().collect();
    let e2_vec: Vec<f64> = e2.into_no_null_iter().collect();

    let loss = parse_loss_function(loss_str);
    let alternative = parse_alternative(alt_str);
    let varestimator = parse_var_estimator(var_est_str);

    match diebold_mariano(&e1_vec, &e2_vec, loss, h, alternative, varestimator) {
        Ok(result) => generic_stats_output(result.statistic, result.p_value, "diebold_mariano"),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "diebold_mariano"),
    }
}

/// Diebold-Mariano test for comparing forecast accuracy.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_diebold_mariano(inputs: &[Series]) -> PolarsResult<Series> {
    diebold_mariano_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_permutation_t_test` expression shim.
pub fn permutation_t_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let y = super::inputs::as_f64(&inputs[1])?;
    let alt_str = inputs[2].str()?.get(0).unwrap_or("two-sided");
    let n_perm = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(999) as usize;
    let seed = inputs[4].u64()?.get(0);

    let x_vec: Vec<f64> = x.into_no_null_iter().collect();
    let y_vec: Vec<f64> = y.into_no_null_iter().collect();

    let alternative = parse_alternative(alt_str);

    match permutation_t_test(&x_vec, &y_vec, alternative, n_perm, seed) {
        Ok(result) => generic_stats_output(result.statistic, result.p_value, "permutation_t_test"),
        Err(_) => generic_stats_output(f64::NAN, f64::NAN, "permutation_t_test"),
    }
}

/// Permutation t-test for comparing two samples.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=stats_output_dtype)]
fn pl_permutation_t_test(inputs: &[Series]) -> PolarsResult<Series> {
    permutation_t_test_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_clark_west` expression shim.
pub fn clark_west_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let e1 = super::inputs::as_f64(&inputs[0])?;
    let e2 = super::inputs::as_f64(&inputs[1])?;
    let h = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(1) as usize;

    let e1_vec: Vec<f64> = e1.into_no_null_iter().collect();
    let e2_vec: Vec<f64> = e2.into_no_null_iter().collect();

    let (statistic, p_value, p_value_two_sided) = match clark_west(&e1_vec, &e2_vec, h) {
        Ok(r) => (r.statistic, r.p_value, r.p_value_two_sided),
        Err(_) => (f64::NAN, f64::NAN, f64::NAN),
    };
    StructChunked::from_series(
        "clark_west".into(),
        1,
        [
            &Series::new("statistic".into(), &[statistic]),
            &Series::new("p_value".into(), &[p_value]),
            &Series::new("p_value_two_sided".into(), &[p_value_two_sided]),
        ]
        .into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Clark-West output type. Field order: statistic, p_value (one-sided, upper tail),
/// then (appended in 0.11.0) p_value_two_sided = 2 * P(Z > |statistic|).
#[cfg(feature = "python")]
fn clark_west_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("p_value_two_sided".into(), DataType::Float64),
    ];
    Ok(Field::new("clark_west".into(), DataType::Struct(fields)))
}

/// Clark-West test for nested model comparison.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=clark_west_output_dtype)]
fn pl_clark_west(inputs: &[Series]) -> PolarsResult<Series> {
    clark_west_fit(inputs)
}

/// SPA output type with additional fields
#[cfg(feature = "python")]
fn spa_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value_consistent".into(), DataType::Float64),
        Field::new("p_value_upper".into(), DataType::Float64),
        Field::new("best_model_idx".into(), DataType::UInt32),
        Field::new("p_value_lower".into(), DataType::Float64),
    ];
    Ok(Field::new("spa_result".into(), DataType::Struct(fields)))
}

/// One SPA-type result: statistic, consistent / upper p-values, best model, lower p-value.
type SpaRow = (f64, f64, f64, Option<usize>, f64);

/// Build the SPA / MSPE-adjusted SPA output struct. `None` gives the all-NaN
/// struct (null `best_model_idx`). Field order: statistic, p_value_consistent,
/// p_value_upper, best_model_idx, p_value_lower (the last appended in 0.10.0).
fn spa_output(r: Option<SpaRow>) -> PolarsResult<Series> {
    let (stat, p_c, p_u, best, p_l) = r.unwrap_or((f64::NAN, f64::NAN, f64::NAN, None, f64::NAN));
    let statistic = Series::new("statistic".into(), &[stat]);
    let p_consistent = Series::new("p_value_consistent".into(), &[p_c]);
    let p_upper = Series::new("p_value_upper".into(), &[p_u]);
    let best_idx = Series::new("best_model_idx".into(), &[best.map(|i| i as u32)]);
    let p_lower = Series::new("p_value_lower".into(), &[p_l]);
    StructChunked::from_series(
        "spa_result".into(),
        1,
        [&statistic, &p_consistent, &p_upper, &best_idx, &p_lower].into_iter(),
    )
    .map(|ca| ca.into_series())
}

/// Public Rust-callable variant. Same input contract as the `pl_spa_test` expression shim.
pub fn spa_test_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let benchmark = super::inputs::as_f64(&inputs[0])?;
    let n_bootstrap = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(999) as usize;
    let block_length = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(5.0);
    let seed = inputs[3].u64()?.get(0);

    let benchmark_vec: Vec<f64> = benchmark.into_no_null_iter().collect();

    // Remaining inputs are model losses
    let model_losses: Vec<Vec<f64>> = inputs[4..]
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect::<PolarsResult<Vec<_>>>()?;

    let result = spa_test(
        &benchmark_vec,
        &model_losses,
        n_bootstrap,
        block_length,
        seed,
    );
    spa_output(result.ok().map(|r| {
        (
            r.statistic,
            r.p_value_consistent,
            r.p_value_upper,
            r.best_model_idx,
            r.p_value_lower,
        )
    }))
}

/// Superior Predictive Ability (SPA) test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=spa_output_dtype)]
fn pl_spa_test(inputs: &[Series]) -> PolarsResult<Series> {
    spa_test_fit(inputs)
}

/// MCS output type. Field order: included_models, mcs_p_value, then (appended in
/// 0.10.0) mcs_p_values (per model, indexed by model) and elimination_order, then
/// (appended in 0.11.0) eliminated_models (model indices in elimination order) and
/// step_p_values (raw per-step p-values of the tested elimination steps; entry `k`
/// belongs to `elimination_order[k]`; the list stops at the first step that is not
/// eliminated, so it is a prefix of the elimination path).
#[cfg(feature = "python")]
fn mcs_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new(
            "included_models".into(),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        Field::new("mcs_p_value".into(), DataType::Float64),
        Field::new(
            "mcs_p_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "elimination_order".into(),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        // Appended in 0.11.0
        Field::new(
            "eliminated_models".into(),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        Field::new(
            "step_p_values".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("mcs_result".into(), DataType::Struct(fields)))
}

/// Build the MCS output struct; `Err` gives empty lists and a NaN p-value.
fn mcs_output(result: Result<MCSResult, StatError>) -> PolarsResult<Series> {
    let to_u32 = |v: &[usize]| v.iter().map(|&i| i as u32).collect::<Vec<u32>>();
    let (included, p_value, p_values, order, eliminated, step_p) = match result {
        Ok(r) => (
            to_u32(&r.included_models),
            r.mcs_p_value,
            r.mcs_p_values,
            to_u32(&r.elimination_order),
            to_u32(&r.eliminated_models),
            r.elimination_sequence
                .iter()
                .map(|s| s.p_value)
                .collect::<Vec<f64>>(),
        ),
        Err(_) => (
            Vec::new(),
            f64::NAN,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    };
    let list = |name: &str, inner: Series| Series::new(name.into(), [inner]);
    let fields = [
        list("included_models", Series::new("".into(), &included)),
        Series::new("mcs_p_value".into(), &[p_value]),
        list("mcs_p_values", Series::new("".into(), &p_values)),
        list("elimination_order", Series::new("".into(), &order)),
        list("eliminated_models", Series::new("".into(), &eliminated)),
        list("step_p_values", Series::new("".into(), &step_p)),
    ];
    StructChunked::from_series("mcs_result".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

fn parse_mcs_statistic(s: &str) -> MCSStatistic {
    match s.to_lowercase().as_str() {
        "max" => MCSStatistic::Max,
        _ => MCSStatistic::Range,
    }
}

fn model_loss_columns(inputs: &[Series]) -> PolarsResult<Vec<Vec<f64>>> {
    inputs
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect()
}

/// Public Rust-callable variant. Same input contract as the `pl_model_confidence_set` expression shim.
///
/// # Input contract
/// `inputs[0]`: alpha (f64). `inputs[1]`: statistic ("range" | "max"). `inputs[2]`:
/// n_bootstrap (u32). `inputs[3]`: block_length (f64, expected block length of the
/// stationary bootstrap; values below 1 are treated as 1). `inputs[4]`: seed (u64,
/// nullable). `inputs[5..]`: one loss Series per model.
pub fn model_confidence_set_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let alpha = super::inputs::as_f64(&inputs[0])?.get(0).unwrap_or(0.1);
    let stat_str = inputs[1].str()?.get(0).unwrap_or("range");
    let n_bootstrap = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let block_length = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(5.0);
    let seed = inputs[4].u64()?.get(0);

    let model_losses = model_loss_columns(&inputs[5..])?;

    mcs_output(model_confidence_set(
        &model_losses,
        alpha,
        parse_mcs_statistic(stat_str),
        n_bootstrap,
        block_length,
        seed,
    ))
}

/// Model Confidence Set (MCS) test.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mcs_output_dtype)]
fn pl_model_confidence_set(inputs: &[Series]) -> PolarsResult<Series> {
    model_confidence_set_fit(inputs)
}

/// Map a bootstrap-method name plus (expected) block length to an upstream
/// [`BootstrapMethod`]: `"iid"`, `"stationary"` (expected block length),
/// `"circular"` and `"moving_block"` (fixed block length). `None` for an unknown
/// name, or for a fixed-block scheme whose block length is not a positive integer.
pub(crate) fn parse_bootstrap_method(name: &str, block_length: f64) -> Option<BootstrapMethod> {
    let fixed = || -> Option<usize> {
        (block_length.is_finite() && block_length >= 1.0 && block_length.fract() == 0.0)
            .then_some(block_length as usize)
    };
    match name.to_lowercase().as_str() {
        "iid" => Some(BootstrapMethod::Iid),
        "stationary" => Some(BootstrapMethod::Stationary {
            expected_block_length: block_length,
        }),
        "circular" => fixed().map(|l| BootstrapMethod::CircularBlock { block_length: l }),
        "moving_block" => fixed().map(|l| BootstrapMethod::MovingBlock { block_length: l }),
        _ => None,
    }
}

/// Public Rust-callable variant. Same input contract as the
/// `pl_model_confidence_set_with_method` expression shim.
///
/// # Input contract
/// As [`model_confidence_set_fit`], with one extra scalar before the model losses:
/// `inputs[0]`: alpha (f64). `inputs[1]`: statistic ("range" | "max"). `inputs[2]`:
/// n_bootstrap (u32). `inputs[3]`: block_length (f64). `inputs[4]`: seed (u64,
/// nullable). `inputs[5]`: bootstrap method ("stationary" | "iid" | "circular" |
/// "moving_block"). `inputs[6..]`: one loss Series per model.
///
/// `"stationary"` is exactly [`model_confidence_set_fit`] (expected block length
/// `block_length`, values below 1 treated as 1). `"moving_block"` with block length
/// `k` is R's `MCS::MCSprocedure(k = k)`. The fixed-block schemes need an integer
/// `block_length >= 1`; an invalid method or block length gives the empty / NaN
/// struct.
pub fn model_confidence_set_with_method_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let alpha = super::inputs::as_f64(&inputs[0])?.get(0).unwrap_or(0.1);
    let stat_str = inputs[1].str()?.get(0).unwrap_or("range");
    let n_bootstrap = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(999) as usize;
    let block_length = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(5.0);
    let seed = inputs[4].u64()?.get(0);
    let method_str = inputs[5].str()?.get(0).unwrap_or("stationary");

    let model_losses = model_loss_columns(&inputs[6..])?;
    let statistic = parse_mcs_statistic(stat_str);

    let result = if method_str.eq_ignore_ascii_case("stationary") {
        model_confidence_set(
            &model_losses,
            alpha,
            statistic,
            n_bootstrap,
            block_length,
            seed,
        )
    } else {
        match parse_bootstrap_method(method_str, block_length) {
            Some(method) => model_confidence_set_with_method(
                &model_losses,
                alpha,
                statistic,
                n_bootstrap,
                method,
                seed,
            ),
            None => Err(StatError::InvalidParameter(format!(
                "invalid bootstrap method {method_str:?} / block_length {block_length}"
            ))),
        }
    };
    mcs_output(result)
}

/// Model Confidence Set (MCS) test with a selectable bootstrap scheme.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=mcs_output_dtype)]
fn pl_model_confidence_set_with_method(inputs: &[Series]) -> PolarsResult<Series> {
    model_confidence_set_with_method_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_mspe_adjusted` expression shim.
pub fn mspe_adjusted_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let benchmark = super::inputs::as_f64(&inputs[0])?;
    let n_bootstrap = super::inputs::as_u32(&inputs[1])?.get(0).unwrap_or(999) as usize;
    let block_length = super::inputs::as_f64(&inputs[2])?.get(0).unwrap_or(5.0);
    let seed = inputs[3].u64()?.get(0);

    let benchmark_vec: Vec<f64> = benchmark.into_no_null_iter().collect();

    // Remaining inputs are model errors
    let model_errors: Vec<Vec<f64>> = inputs[4..]
        .iter()
        .map(|s| super::inputs::as_f64(s).map(|ca| ca.into_no_null_iter().collect()))
        .collect::<PolarsResult<Vec<_>>>()?;

    let result = mspe_adjusted_spa(
        &benchmark_vec,
        &model_errors,
        n_bootstrap,
        block_length,
        seed,
    );
    spa_output(result.ok().map(|r| {
        (
            r.statistic,
            r.p_value_consistent,
            r.p_value_upper,
            r.best_model_idx,
            r.p_value_lower,
        )
    }))
}

/// MSPE-Adjusted SPA test for nested models.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=spa_output_dtype)]
fn pl_mspe_adjusted(inputs: &[Series]) -> PolarsResult<Series> {
    mspe_adjusted_fit(inputs)
}
