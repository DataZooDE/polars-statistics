//! Non-parametric survival analysis wrapping `anofox_statistics::survival` (crate 0.10.1):
//! the Kaplan-Meier estimator with Greenwood standard errors and pointwise confidence
//! intervals (R `survival::survfit`) and the k-group log-rank test
//! (R `survival::survdiff`, `rho = 0`).
//!
//! Both read `time` (f64) and `event` (bool or 0/1) columns. Rows with a null or
//! non-finite time, a null event (or, for the log-rank test, a null group) are dropped
//! first; an event value other than 0 / 1 is an error.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::{kaplan_meier, log_rank, KmConfType};

use crate::expressions::output_types::{list_f64_field, list_u32_field, struct_output};

/// Read the `(time, event)` columns, plus the optional `group` column, dropping rows
/// with a null or non-finite time, a null event or a null group.
///
/// # Errors
/// Columns of unequal length, an event value other than 0 / 1 (`false` / `true`), or a
/// group column that is not `String`.
fn survival_rows(
    time: &Series,
    event: &Series,
    group: Option<&Series>,
) -> PolarsResult<(Vec<f64>, Vec<bool>, Vec<String>)> {
    let t_ca = super::inputs::as_f64(time)?;
    let e_ca = super::inputs::as_f64(event)?;
    let g_ca = match group {
        Some(g) => Some(g.str()?.clone()),
        None => None,
    };
    let n = t_ca.len();
    if e_ca.len() != n || g_ca.as_ref().is_some_and(|g| g.len() != n) {
        return Err(polars_err!(
            ComputeError: "time, event and group must have equal length"
        ));
    }
    let mut t_out = Vec::with_capacity(t_ca.len());
    let mut e_out = Vec::with_capacity(t_ca.len());
    let mut g_out = Vec::new();
    for i in 0..t_ca.len() {
        let (Some(t), Some(e)) = (t_ca.get(i), e_ca.get(i)) else {
            continue;
        };
        let g = match &g_ca {
            Some(ca) => match ca.get(i) {
                Some(g) => Some(g.to_string()),
                None => continue,
            },
            None => None,
        };
        if !t.is_finite() {
            continue;
        }
        let ev = if e == 1.0 {
            true
        } else if e == 0.0 {
            false
        } else {
            return Err(polars_err!(
                ComputeError: "event must be boolean or 0/1 (1 = event, 0 = censored), got {}", e
            ));
        };
        t_out.push(t);
        e_out.push(ev);
        if let Some(g) = g {
            g_out.push(g);
        }
    }
    Ok((t_out, e_out, g_out))
}

/// Parse the Kaplan-Meier interval transformation (`"log"`, `"log-log"`, `"plain"`).
fn parse_conf_type(s: &str) -> PolarsResult<KmConfType> {
    s.parse::<KmConfType>()
        .map_err(|e| polars_err!(ComputeError: "kaplan_meier: {}", e))
}

/// Output dtype of `kaplan_meier`: struct{time, n_risk, n_event, n_censor, survival,
/// std_err, ci_lower, ci_upper, n, std_err_log}, one list entry per distinct time.
#[cfg(feature = "python")]
fn kaplan_meier_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let lf = || DataType::List(Box::new(DataType::Float64));
    let lu = || DataType::List(Box::new(DataType::UInt32));
    let fields = vec![
        Field::new("time".into(), lf()),
        Field::new("n_risk".into(), lu()),
        Field::new("n_event".into(), lu()),
        Field::new("n_censor".into(), lu()),
        Field::new("survival".into(), lf()),
        Field::new("std_err".into(), lf()),
        Field::new("ci_lower".into(), lf()),
        Field::new("ci_upper".into(), lf()),
        Field::new("n".into(), DataType::UInt32),
        Field::new("std_err_log".into(), lf()),
    ];
    Ok(Field::new("kaplan_meier".into(), DataType::Struct(fields)))
}

fn to_u32(v: &[usize]) -> Vec<u32> {
    v.iter().map(|&x| x as u32).collect()
}

/// Public Rust-callable variant. Same input contract as the `pl_kaplan_meier`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: time (f64, nullable). `inputs[1]`: event (bool or 0/1 numeric,
/// nullable; 1 = event observed, 0 = right-censored). `inputs[2]`: conf_type (String
/// scalar: `"log"` (default), `"log-log"` or `"plain"`). `inputs[3]`: conf_level (f64
/// scalar, default 0.95).
///
/// One list entry per distinct observed time (event or censoring), as the rows of R
/// `survfit(Surv(time, event) ~ 1, conf.type, conf.int)`. `std_err` is the Greenwood SE
/// of `S(t)` (R `summary(fit)$std.err`, NaN once `S(t) = 0`); `std_err_log` is the SE of
/// `log S(t)` (R `fit$std.err`, `+inf` once `S(t) = 0`). Rows with a null or non-finite
/// time or a null event are dropped; no usable rows (or `conf_level` outside (0, 1))
/// give empty lists and a null `n`.
///
/// # Errors
/// Columns of unequal length, an event value other than 0 / 1, or an unknown
/// `conf_type`.
pub fn kaplan_meier_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let conf_type = parse_conf_type(inputs[2].str()?.get(0).unwrap_or("log"))?;
    let conf_level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let (time, event, _) = survival_rows(&inputs[0], &inputs[1], None)?;
    let r = kaplan_meier(&time, &event, conf_type, conf_level).ok();
    let n = r.as_ref().map(|r| r.n as u32);
    let empty_f: Vec<f64> = Vec::new();
    let empty_u: Vec<usize> = Vec::new();
    let f = |pick: fn(&anofox_statistics::KaplanMeierResult) -> &Vec<f64>| -> &[f64] {
        r.as_ref().map(|r| pick(r).as_slice()).unwrap_or(&empty_f)
    };
    let u = |pick: fn(&anofox_statistics::KaplanMeierResult) -> &Vec<usize>| -> Vec<u32> {
        to_u32(r.as_ref().map(|r| pick(r).as_slice()).unwrap_or(&empty_u))
    };
    struct_output(
        "kaplan_meier",
        &[
            list_f64_field("time", f(|r| &r.time)),
            list_u32_field("n_risk", &u(|r| &r.n_risk)),
            list_u32_field("n_event", &u(|r| &r.n_event)),
            list_u32_field("n_censor", &u(|r| &r.n_censor)),
            list_f64_field("survival", f(|r| &r.survival)),
            list_f64_field("std_err", f(|r| &r.std_err)),
            list_f64_field("ci_lower", f(|r| &r.conf_low)),
            list_f64_field("ci_upper", f(|r| &r.conf_high)),
            Series::new("n".into(), &[n]),
            list_f64_field("std_err_log", f(|r| &r.std_err_log)),
        ],
    )
}

/// Kaplan-Meier survival curve with Greenwood SEs and pointwise CIs.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=kaplan_meier_output_dtype)]
fn pl_kaplan_meier(inputs: &[Series]) -> PolarsResult<Series> {
    kaplan_meier_fit(inputs)
}

/// Output dtype of `log_rank`: struct{statistic, df, p_value, groups: List(String),
/// n: List(UInt32), observed: List(Float64), expected: List(Float64)}.
#[cfg(feature = "python")]
fn log_rank_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("df".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("groups".into(), DataType::List(Box::new(DataType::String))),
        Field::new("n".into(), DataType::List(Box::new(DataType::UInt32))),
        Field::new(
            "observed".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            "expected".into(),
            DataType::List(Box::new(DataType::Float64)),
        ),
    ];
    Ok(Field::new("log_rank".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_log_rank` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: time (f64, nullable). `inputs[1]`: event (bool or 0/1 numeric,
/// nullable). `inputs[2]`: group (String, nullable).
///
/// The k-group log-rank test of R `survdiff(Surv(time, event) ~ group)`: `statistic`
/// is the chi-squared statistic with `df` = (groups with a positive expected count) - 1.
/// `groups`, `n`, `observed` and `expected` are parallel lists, one entry per group in
/// sorted-label order (R's factor levels). Rows with a null or non-finite time, a null
/// event or a null group are dropped. Fewer than 2 groups, no rows or a singular
/// variance matrix give NaN statistics and empty lists.
///
/// # Errors
/// Columns of unequal length, or an event value other than 0 / 1.
pub fn log_rank_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (time, event, group) = survival_rows(&inputs[0], &inputs[1], Some(&inputs[2]))?;
    let (stat, df, p, groups, n, obs, exp) = match log_rank(&time, &event, &group) {
        Ok(r) => (
            r.chisq,
            r.df,
            r.p_value,
            r.groups,
            to_u32(&r.n),
            r.observed,
            r.expected,
        ),
        Err(_) => (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    };
    let groups_s = Series::new("".into(), groups);
    struct_output(
        "log_rank",
        &[
            Series::new("statistic".into(), &[stat]),
            Series::new("df".into(), &[df]),
            Series::new("p_value".into(), &[p]),
            Series::new("groups".into(), [groups_s]),
            list_u32_field("n", &n),
            list_f64_field("observed", &obs),
            list_f64_field("expected", &exp),
        ],
    )
}

/// k-group log-rank test of equal survival.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=log_rank_output_dtype)]
fn pl_log_rank(inputs: &[Series]) -> PolarsResult<Series> {
    log_rank_fit(inputs)
}
