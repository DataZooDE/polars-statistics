//! Model evaluation wrapping `anofox_statistics::{classification, metrics}` (crate 0.10.1)
//! and `anofox_regression::diagnostics::accuracy` (crate 0.12.2) where the two overlap:
//!
//! - binary classification scores: `auc` (with the exact random-classifier p-value, and
//!   case weights through `Hmisc::somers2`), `brier_score` (weighted through rms's
//!   definition), `log_loss`;
//! - curves: `roc_curve`, `pr_curve`, `calibration_curve` (parallel list fields);
//! - the null distribution of the AUC: `auc_null_quantile`, `auc_null_p_value`
//!   (elementwise, as `ptukey`);
//! - metric suites: `confusion_matrix`, `classification_metrics`, `regression_metrics`,
//!   `ndcg_at_k`, `ranking_metrics`.
//!
//! Binary labels arrive as `Float64` 0/1 (the Python wrapper maps booleans and
//! `pos_label` to 0/1). Rows with a null label or a null / NaN score are dropped first;
//! a label other than 0 / 1 is an error. Data that leaves a score undefined (one class
//! only, no rows) gives NaN or empty lists, never an exception, so one bad group does
//! not fail a `group_by`.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_statistics::classification::{
    auc, auc_null_p_value, auc_null_quantile, brier_score, calibration_curve_with_conf_level,
    log_loss, pr_curve, roc_curve,
};
use anofox_statistics::metrics::{
    classification_metrics, confusion_matrix, ndcg_at_k, ranking_metrics, regression_metrics,
    Average, ClassificationOptions, RankingOptions,
};

use crate::expressions::output_types::{list_f64_field, list_u32_field, struct_output};

// =============================================================================
// Shared input helpers
// =============================================================================

/// Optional case-weight column: a column that is entirely null (the Python wrapper
/// passes `lit(None)` when no weights are given) means "no weights".
pub(crate) fn optional_weights(s: &Series) -> PolarsResult<Option<Float64Chunked>> {
    if s.null_count() == s.len() {
        return Ok(None);
    }
    Ok(Some(super::inputs::as_f64(s)?))
}

/// Value at row `i` of a column that is either length 1 (broadcast) or full length.
fn at(ca: &Float64Chunked, i: usize) -> Option<f64> {
    if ca.len() == 1 {
        ca.get(0)
    } else {
        ca.get(i)
    }
}

/// Usable `(scores, labels, weights)` rows of a binary classification input.
type BinaryRows = (Vec<f64>, Vec<bool>, Option<Vec<f64>>);

/// Read a 0/1 label column and a score column (plus optional weights), dropping rows
/// with a null label, a null / NaN score or a null weight.
///
/// # Errors
/// Columns of unequal length, or a label other than 0 / 1.
fn binary_rows(
    label: &Series,
    score: &Series,
    weights: Option<&Float64Chunked>,
) -> PolarsResult<BinaryRows> {
    let l = super::inputs::as_f64(label)?;
    let s = super::inputs::as_f64(score)?;
    let n = l.len();
    if s.len() != n || weights.is_some_and(|w| w.len() != n && w.len() != 1) {
        return Err(polars_err!(
            ComputeError: "label, score and weights must have equal length"
        ));
    }
    let mut so = Vec::with_capacity(n);
    let mut lo = Vec::with_capacity(n);
    let mut wo = weights.map(|_| Vec::with_capacity(n));
    for i in 0..n {
        let (Some(y), Some(x)) = (l.get(i), s.get(i)) else {
            continue;
        };
        if x.is_nan() {
            continue;
        }
        let w = match weights {
            Some(w) => match at(w, i) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        let b = if y == 1.0 {
            true
        } else if y == 0.0 {
            false
        } else {
            return Err(polars_err!(
                ComputeError: "labels must be boolean or 0/1 (1 = positive class), got {}; \
                pass pos_label= for other encodings", y
            ));
        };
        so.push(x);
        lo.push(b);
        if let (Some(wo), Some(w)) = (wo.as_mut(), w) {
            wo.push(w);
        }
    }
    Ok((so, lo, wo))
}

fn as_01(labels: &[bool]) -> Vec<f64> {
    labels.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()
}

// =============================================================================
// auc
// =============================================================================

/// Output dtype of `auc`: struct{auc, dxy, n_pos, n_neg, p_value}.
#[cfg(feature = "python")]
fn auc_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("auc".into(), DataType::Float64),
        Field::new("dxy".into(), DataType::Float64),
        Field::new("n_pos".into(), DataType::UInt32),
        Field::new("n_neg".into(), DataType::UInt32),
        Field::new("p_value".into(), DataType::Float64),
    ];
    Ok(Field::new("auc".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_auc` expression shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: score (f64, nullable).
/// `inputs[2]`: case weights (f64; an all-null column means unweighted).
///
/// Unweighted, `auc` is the trapezoidal ROC area of `anofox_statistics::classification::auc`
/// (scikit-learn `roc_auc_score`, pROC `auc`; ties count 1/2) and `p_value` the exact
/// one-sided probability that a random classifier reaches at least this AUC
/// (`auc_null_p_value`, R `pwilcox`). With weights, `auc` / `dxy` are
/// `Hmisc::somers2(p, y, weights)` (`anofox_regression::diagnostics::accuracy::somers2`)
/// and `p_value` is NaN (the null distribution assumes unit weights). `dxy` is
/// Somers' `Dxy = 2 (auc - 0.5)`. One class only or no rows give NaN.
///
/// # Errors
/// Columns of unequal length, a label other than 0 / 1, or invalid weights.
pub fn auc_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let w = optional_weights(&inputs[2])?;
    let (score, label, weights) = binary_rows(&inputs[0], &inputs[1], w.as_ref())?;
    let n_pos = label.iter().filter(|&&b| b).count();
    let n_neg = label.len() - n_pos;
    let (a, p) = match &weights {
        None => match auc(&score, &label) {
            Ok(a) => (a, auc_null_p_value(a, n_pos, n_neg).unwrap_or(f64::NAN)),
            Err(_) => (f64::NAN, f64::NAN),
        },
        Some(w) => {
            let y = as_01(&label);
            let r = anofox_regression::diagnostics::accuracy::somers2(&score, &y, Some(w))
                .map_err(|e| polars_err!(ComputeError: "auc: {}", e));
            match r {
                Ok(s) => (s.c, f64::NAN),
                Err(e) if w.iter().any(|v| !v.is_finite() || *v < 0.0) => return Err(e),
                Err(_) => (f64::NAN, f64::NAN),
            }
        }
    };
    struct_output(
        "auc",
        &[
            Series::new("auc".into(), &[a]),
            Series::new("dxy".into(), &[2.0 * (a - 0.5)]),
            Series::new("n_pos".into(), &[n_pos as u32]),
            Series::new("n_neg".into(), &[n_neg as u32]),
            Series::new("p_value".into(), &[p]),
        ],
    )
}

/// ROC AUC with its random-classifier p-value (or Somers' C with case weights).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=auc_output_dtype)]
fn pl_auc(inputs: &[Series]) -> PolarsResult<Series> {
    auc_fit(inputs)
}

// =============================================================================
// brier_score / log_loss
// =============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_brier_score`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: predicted probability (f64,
/// nullable). `inputs[2]`: case weights (f64; an all-null column means unweighted).
///
/// Unweighted: `anofox_statistics::classification::brier_score` (scikit-learn
/// `brier_score_loss`). Weighted: `sum w (p - y)^2 / sum w`
/// (`anofox_regression::diagnostics::accuracy::brier_score`, the rms `Brier`). No rows
/// give NaN.
///
/// # Errors
/// Unequal lengths, a label other than 0 / 1, a probability outside `[0, 1]`, or
/// invalid weights.
pub fn brier_score_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let w = optional_weights(&inputs[2])?;
    let (p, label, weights) = binary_rows(&inputs[0], &inputs[1], w.as_ref())?;
    let name = "brier_score".into();
    if p.is_empty() {
        return Ok(Series::new(name, &[f64::NAN]));
    }
    if let Some(bad) = p.iter().find(|v| !(0.0..=1.0).contains(*v)) {
        return Err(polars_err!(
            ComputeError: "brier_score: probabilities must be in [0, 1], got {}", bad
        ));
    }
    let v = match &weights {
        None => brier_score(&p, &label).map_err(|e| polars_err!(ComputeError: "{}", e))?,
        Some(w) => {
            match anofox_regression::diagnostics::accuracy::brier_score(&as_01(&label), &p, Some(w))
            {
                Ok(v) => v,
                Err(anofox_regression::diagnostics::accuracy::AccuracyError::TooFew(_)) => f64::NAN,
                Err(e) => return Err(polars_err!(ComputeError: "brier_score: {}", e)),
            }
        }
    };
    Ok(Series::new(name, &[v]))
}

/// Brier score of predicted probabilities.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_brier_score(inputs: &[Series]) -> PolarsResult<Series> {
    brier_score_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_log_loss` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: predicted probability (f64,
/// nullable).
///
/// Mean binary cross-entropy (scikit-learn `log_loss`), probabilities clipped to
/// `[eps, 1 - eps]`. No rows give NaN.
///
/// # Errors
/// Unequal lengths, a label other than 0 / 1, or a probability outside `[0, 1]`.
pub fn log_loss_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (p, label, _) = binary_rows(&inputs[0], &inputs[1], None)?;
    let v = if p.is_empty() {
        f64::NAN
    } else {
        log_loss(&p, &label).map_err(|e| polars_err!(ComputeError: "log_loss: {}", e))?
    };
    Ok(Series::new("log_loss".into(), &[v]))
}

/// Mean binary cross-entropy of predicted probabilities.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_log_loss(inputs: &[Series]) -> PolarsResult<Series> {
    log_loss_fit(inputs)
}

// =============================================================================
// Curves
// =============================================================================

#[cfg(feature = "python")]
fn list_f64_dtype() -> DataType {
    DataType::List(Box::new(DataType::Float64))
}

/// Output dtype of `roc_curve`: struct{thresholds, fpr, tpr} (parallel lists).
#[cfg(feature = "python")]
fn roc_curve_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("thresholds".into(), list_f64_dtype()),
        Field::new("fpr".into(), list_f64_dtype()),
        Field::new("tpr".into(), list_f64_dtype()),
    ];
    Ok(Field::new("roc_curve".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_roc_curve` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: score (f64, nullable).
/// `inputs[2]`: drop_intermediate (bool scalar, default true).
///
/// scikit-learn `roc_curve`: the first point is `(0, 0)` at threshold `+inf`; tied scores
/// form one point. No rows give empty lists; one class only gives NaN rates.
///
/// # Errors
/// Unequal lengths or a label other than 0 / 1.
pub fn roc_curve_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let drop = inputs[2].bool()?.get(0).unwrap_or(true);
    let (score, label, _) = binary_rows(&inputs[0], &inputs[1], None)?;
    let r = roc_curve(&score, &label, drop).ok();
    let e: Vec<f64> = Vec::new();
    let (t, f, p) = match &r {
        Some(r) => (&r.thresholds, &r.fpr, &r.tpr),
        None => (&e, &e, &e),
    };
    struct_output(
        "roc_curve",
        &[
            list_f64_field("thresholds", t),
            list_f64_field("fpr", f),
            list_f64_field("tpr", p),
        ],
    )
}

/// ROC curve (scikit-learn `roc_curve`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=roc_curve_output_dtype)]
fn pl_roc_curve(inputs: &[Series]) -> PolarsResult<Series> {
    roc_curve_fit(inputs)
}

/// Output dtype of `pr_curve`: struct{thresholds, precision, recall} (parallel lists).
#[cfg(feature = "python")]
fn pr_curve_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("thresholds".into(), list_f64_dtype()),
        Field::new("precision".into(), list_f64_dtype()),
        Field::new("recall".into(), list_f64_dtype()),
    ];
    Ok(Field::new("pr_curve".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_pr_curve` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: score (f64, nullable).
///
/// scikit-learn `precision_recall_curve`: one point per distinct score by increasing
/// threshold, then the point `(precision = 1, recall = 0)`. scikit-learn gives that last
/// point no threshold; here it gets `+inf` so the three lists are parallel. No rows give
/// empty lists.
///
/// # Errors
/// Unequal lengths or a label other than 0 / 1.
pub fn pr_curve_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (score, label, _) = binary_rows(&inputs[0], &inputs[1], None)?;
    let r = pr_curve(&score, &label).ok();
    let (t, p, rc) = match r {
        Some(r) => {
            let mut t = r.thresholds;
            t.push(f64::INFINITY);
            (t, r.precision, r.recall)
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    struct_output(
        "pr_curve",
        &[
            list_f64_field("thresholds", &t),
            list_f64_field("precision", &p),
            list_f64_field("recall", &rc),
        ],
    )
}

/// Precision-recall curve (scikit-learn `precision_recall_curve`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=pr_curve_output_dtype)]
fn pl_pr_curve(inputs: &[Series]) -> PolarsResult<Series> {
    pr_curve_fit(inputs)
}

/// Output dtype of `calibration_curve`: struct{bin: list[u32], mean_pred, frac_pos,
/// n: list[u32], ci_lower, ci_upper}.
#[cfg(feature = "python")]
fn calibration_curve_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let lu = || DataType::List(Box::new(DataType::UInt32));
    let fields = vec![
        Field::new("bin".into(), lu()),
        Field::new("mean_pred".into(), list_f64_dtype()),
        Field::new("frac_pos".into(), list_f64_dtype()),
        Field::new("n".into(), lu()),
        Field::new("ci_lower".into(), list_f64_dtype()),
        Field::new("ci_upper".into(), list_f64_dtype()),
    ];
    Ok(Field::new(
        "calibration_curve".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant. Same input contract as the `pl_calibration_curve`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: label (0/1 or bool, nullable). `inputs[1]`: predicted probability (f64,
/// nullable). `inputs[2]`: n_bins (u32 scalar, default 10). `inputs[3]`: conf_level (f64
/// scalar, default 0.95).
///
/// scikit-learn `calibration_curve(strategy = "uniform")` plus a Wilson interval for the
/// fraction of positives per bin; empty bins are omitted. No rows give empty lists.
///
/// # Errors
/// Unequal lengths, a label other than 0 / 1, a probability outside `[0, 1]`,
/// `n_bins == 0` or `conf_level` outside (0, 1).
pub fn calibration_curve_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let n_bins = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(10) as usize;
    let conf_level = super::inputs::as_f64(&inputs[3])?.get(0).unwrap_or(0.95);
    let (p, label, _) = binary_rows(&inputs[0], &inputs[1], None)?;
    let bins = if p.is_empty() {
        Vec::new()
    } else {
        calibration_curve_with_conf_level(&p, &label, n_bins, conf_level)
            .map_err(|e| polars_err!(ComputeError: "calibration_curve: {}", e))?
            .bins
    };
    let f = |g: fn(&anofox_statistics::classification::CalibrationBin) -> f64| -> Vec<f64> {
        bins.iter().map(g).collect()
    };
    let u = |g: fn(&anofox_statistics::classification::CalibrationBin) -> usize| -> Vec<u32> {
        bins.iter().map(|b| g(b) as u32).collect()
    };
    struct_output(
        "calibration_curve",
        &[
            list_u32_field("bin", &u(|b| b.bin)),
            list_f64_field("mean_pred", &f(|b| b.mean_pred)),
            list_f64_field("frac_pos", &f(|b| b.frac_pos)),
            list_u32_field("n", &u(|b| b.n)),
            list_f64_field("ci_lower", &f(|b| b.conf_low)),
            list_f64_field("ci_upper", &f(|b| b.conf_high)),
        ],
    )
}

/// Calibration (reliability) curve with Wilson intervals.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=calibration_curve_output_dtype)]
fn pl_calibration_curve(inputs: &[Series]) -> PolarsResult<Series> {
    calibration_curve_fit(inputs)
}

// =============================================================================
// AUC null distribution (elementwise)
// =============================================================================

/// Elementwise map over three f64 columns, each length 1 (broadcast) or `n`.
pub(crate) fn elementwise3(
    name: &str,
    cols: &[Series],
    f: impl Fn(f64, f64, f64) -> f64,
) -> PolarsResult<Series> {
    let cas: Vec<Float64Chunked> = cols
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<_>>()?;
    let n = cas.iter().map(|c| c.len()).max().unwrap_or(0);
    if cas.iter().any(|c| c.len() != 1 && c.len() != n) {
        return Err(polars_err!(ComputeError: "{}: arguments must have equal length", name));
    }
    let out: Vec<Option<f64>> = (0..n)
        .map(|i| Some(f(at(&cas[0], i)?, at(&cas[1], i)?, at(&cas[2], i)?)))
        .collect();
    Ok(Series::new(name.into(), out))
}

/// Non-negative integral f64 as usize (NaN otherwise).
fn count(v: f64) -> Option<usize> {
    (v.is_finite() && v >= 0.0 && v.fract() == 0.0).then_some(v as usize)
}

/// Public Rust-callable variant. Same input contract as the `pl_auc_null_quantile`
/// expression shim.
///
/// # Input contract
/// `inputs[0..3]`: n_pos, n_neg, prob (f64, each length 1 or n).
///
/// Quantile of the AUC of a random classifier, R `qwilcox(prob, n_pos, n_neg) / (n_pos
/// n_neg)` (exact for `n_pos n_neg <= 10000`, normal approximation beyond). Invalid
/// arguments give NaN.
pub fn auc_null_quantile_fit(inputs: &[Series]) -> PolarsResult<Series> {
    elementwise3("auc_null_quantile", &inputs[0..3], |a, b, p| {
        match (count(a), count(b)) {
            (Some(a), Some(b)) => auc_null_quantile(a, b, p).unwrap_or(f64::NAN),
            _ => f64::NAN,
        }
    })
}

/// Quantile of the AUC of a random classifier.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_auc_null_quantile(inputs: &[Series]) -> PolarsResult<Series> {
    auc_null_quantile_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the `pl_auc_null_p_value`
/// expression shim.
///
/// # Input contract
/// `inputs[0..3]`: auc, n_pos, n_neg (f64, each length 1 or n).
///
/// `P(AUC_random >= auc)`, R `pwilcox(ceiling(u) - 1, n_pos, n_neg, lower.tail = FALSE)`
/// with `u = auc n_pos n_neg`. Invalid arguments give NaN.
pub fn auc_null_p_value_fit(inputs: &[Series]) -> PolarsResult<Series> {
    elementwise3("auc_null_p_value", &inputs[0..3], |a, np, nn| {
        match (count(np), count(nn)) {
            (Some(np), Some(nn)) => auc_null_p_value(a, np, nn).unwrap_or(f64::NAN),
            _ => f64::NAN,
        }
    })
}

/// One-sided p-value of an AUC against random scores.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_auc_null_p_value(inputs: &[Series]) -> PolarsResult<Series> {
    auc_null_p_value_fit(inputs)
}

// =============================================================================
// Multi-class labels
// =============================================================================

/// Labels of a confusion matrix: integer codes (compared numerically) or strings
/// (compared lexicographically).
enum Labels {
    Int(Vec<i64>, Vec<i64>),
    Str(Vec<String>, Vec<String>),
}

/// An integer label code: an integral number (`"2"`, `"2.0"`) or a boolean
/// (`"true"` = 1, `"false"` = 0).
fn int_label(s: &str) -> Option<i64> {
    match s {
        "true" => Some(1),
        "false" => Some(0),
        _ => s
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && v.fract() == 0.0)
            .map(|v| v as i64),
    }
}

/// Read `(y_true, y_pred)` as labels, dropping rows where either is null. Both columns
/// are read as strings (the Python wrapper casts them, so Categorical / Enum columns
/// work); when every label is an integral number or a boolean the labels are compared
/// as integers, otherwise as strings.
fn label_rows(y_true: &Series, y_pred: &Series) -> PolarsResult<Labels> {
    if y_true.len() != y_pred.len() {
        return Err(polars_err!(ComputeError: "y_true and y_pred must have equal length"));
    }
    let a = y_true.cast(&DataType::String)?;
    let b = y_pred.cast(&DataType::String)?;
    let (a, b) = (a.str()?, b.str()?);
    let mut ta = Vec::with_capacity(a.len());
    let mut pa = Vec::with_capacity(a.len());
    for (x, y) in a.iter().zip(b.iter()) {
        if let (Some(x), Some(y)) = (x, y) {
            ta.push(x.to_string());
            pa.push(y.to_string());
        }
    }
    let ints: Option<(Vec<i64>, Vec<i64>)> = ta
        .iter()
        .map(|v| int_label(v))
        .collect::<Option<Vec<_>>>()
        .zip(pa.iter().map(|v| int_label(v)).collect::<Option<Vec<_>>>());
    Ok(match ints {
        Some((t, p)) => Labels::Int(t, p),
        None => Labels::Str(ta, pa),
    })
}

/// One-row `List(List(UInt64))` field holding the rows of `m`.
fn list_list_u64_field(name: &str, m: &[Vec<u64>]) -> Series {
    let outer = if m.is_empty() {
        Series::new_empty("".into(), &DataType::List(Box::new(DataType::UInt64)))
    } else {
        let rows: Vec<Series> = m
            .iter()
            .map(|r| Series::new("".into(), r.as_slice()))
            .collect();
        Series::new("".into(), rows)
    };
    Series::new(name.into(), [outer])
}

fn list_str_field(name: &str, v: &[String]) -> Series {
    let inner = Series::new("".into(), v);
    let inner = if v.is_empty() {
        Series::new_empty("".into(), &DataType::String)
    } else {
        inner
    };
    Series::new(name.into(), [inner])
}

/// Output dtype of `confusion_matrix`: struct{labels: list[str], counts:
/// list[list[u64]]}.
#[cfg(feature = "python")]
fn confusion_matrix_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("labels".into(), DataType::List(Box::new(DataType::String))),
        Field::new(
            "counts".into(),
            DataType::List(Box::new(DataType::List(Box::new(DataType::UInt64)))),
        ),
    ];
    Ok(Field::new(
        "confusion_matrix".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant. Same input contract as the `pl_confusion_matrix`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: y_true, `inputs[1]`: y_pred (any dtype castable to String, nullable;
/// labels that are all integral numbers or booleans compare as integers, others as
/// strings).
///
/// `counts[i][j]` is the number of rows with true label `labels[i]` predicted as
/// `labels[j]` (scikit-learn `confusion_matrix`); `labels` is the sorted union of both
/// columns, rendered as strings. No rows give empty lists.
///
/// # Errors
/// Unequal lengths.
pub fn confusion_matrix_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (labels, counts) = match label_rows(&inputs[0], &inputs[1])? {
        Labels::Int(t, p) => match confusion_matrix(&t, &p) {
            Ok(cm) => (cm.labels.iter().map(|v| v.to_string()).collect(), cm.counts),
            Err(_) => (Vec::new(), Vec::new()),
        },
        Labels::Str(t, p) => match confusion_matrix(&t, &p) {
            Ok(cm) => (cm.labels, cm.counts),
            Err(_) => (Vec::new(), Vec::new()),
        },
    };
    struct_output(
        "confusion_matrix",
        &[
            list_str_field("labels", &labels),
            list_list_u64_field("counts", &counts),
        ],
    )
}

/// Confusion matrix of predicted against true class labels.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=confusion_matrix_output_dtype)]
fn pl_confusion_matrix(inputs: &[Series]) -> PolarsResult<Series> {
    confusion_matrix_fit(inputs)
}

const CLASSIFICATION_FIELDS: [&str; 8] = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "balanced_accuracy",
    "mcc",
    "cohen_kappa",
];

/// Output dtype of `classification_metrics`: struct{n: u32, accuracy, precision,
/// recall, f1, specificity, balanced_accuracy, mcc, cohen_kappa}.
#[cfg(feature = "python")]
fn classification_metrics_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n".into(), DataType::UInt32)];
    fields.extend(
        CLASSIFICATION_FIELDS
            .iter()
            .map(|f| Field::new((*f).into(), DataType::Float64)),
    );
    Ok(Field::new(
        "classification_metrics".into(),
        DataType::Struct(fields),
    ))
}

fn parse_average<T: Clone>(s: &str, pos: Option<T>) -> PolarsResult<Average<T>> {
    match s {
        "binary" => pos.map(Average::Binary).ok_or_else(
            || polars_err!(ComputeError: "average=\"binary\" needs pos_label (the positive class)"),
        ),
        "macro" => Ok(Average::Macro),
        "micro" => Ok(Average::Micro),
        "weighted" => Ok(Average::Weighted),
        other => Err(polars_err!(
            ComputeError: "average must be binary, macro, micro or weighted, got {}", other
        )),
    }
}

/// Public Rust-callable variant. Same input contract as the
/// `pl_classification_metrics` expression shim.
///
/// # Input contract
/// `inputs[0]`: y_true, `inputs[1]`: y_pred (as `confusion_matrix_fit`). `inputs[2]`:
/// average (String scalar: `"binary"`, `"macro"` (default), `"micro"` or `"weighted"`).
/// `inputs[3]`: pos_label (String scalar, nullable; the positive class for `"binary"`,
/// parsed as an integer for numeric labels; default `"1"`). `inputs[4]`: zero_division
/// (f64 scalar, default 0).
///
/// scikit-learn `precision_score` / `recall_score` / `f1_score(average, zero_division)`,
/// `accuracy_score`, `balanced_accuracy_score`, `matthews_corrcoef`,
/// `cohen_kappa_score`; specificity as yardstick `spec`. No rows give NaN metrics and
/// `n = 0`.
///
/// # Errors
/// Unequal lengths, an unknown `average`, a non-integer `pos_label` for integer labels, or `"binary"` with more than two classes or two classes
/// without `pos_label` (as scikit-learn).
pub fn classification_metrics_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let average = inputs[2].str()?.get(0).unwrap_or("macro").to_string();
    let pos = inputs[3].str()?.get(0).map(|s| s.to_string());
    let zero_division = super::inputs::as_f64(&inputs[4])?.get(0).unwrap_or(0.0);
    let err = |e: anofox_statistics::StatError| polars_err!(ComputeError: "classification_metrics: {}", e);
    let r = match label_rows(&inputs[0], &inputs[1])? {
        Labels::Int(t, p) => {
            let pos = match pos.as_deref() {
                None => Some(1),
                Some(s) => Some(int_label(s).ok_or_else(
                    || polars_err!(ComputeError: "pos_label {} is not an integer class label", s),
                )?),
            };
            let o = ClassificationOptions {
                average: parse_average(&average, pos)?,
                zero_division,
            };
            if t.is_empty() {
                None
            } else {
                let m = classification_metrics(&t, &p, &o).map_err(err)?;
                Some((
                    m.n,
                    [
                        m.accuracy,
                        m.precision,
                        m.recall,
                        m.f1,
                        m.specificity,
                        m.balanced_accuracy,
                        m.mcc,
                        m.cohen_kappa,
                    ],
                ))
            }
        }
        Labels::Str(t, p) => {
            let o = ClassificationOptions {
                average: parse_average(&average, pos)?,
                zero_division,
            };
            if t.is_empty() {
                None
            } else {
                let m = classification_metrics(&t, &p, &o).map_err(err)?;
                Some((
                    m.n,
                    [
                        m.accuracy,
                        m.precision,
                        m.recall,
                        m.f1,
                        m.specificity,
                        m.balanced_accuracy,
                        m.mcc,
                        m.cohen_kappa,
                    ],
                ))
            }
        }
    };
    let (n, vals) = r.unwrap_or((0, [f64::NAN; 8]));
    let mut fields = vec![Series::new("n".into(), &[n as u32])];
    fields.extend(
        CLASSIFICATION_FIELDS
            .iter()
            .zip(vals)
            .map(|(f, v)| Series::new((*f).into(), &[v])),
    );
    struct_output("classification_metrics", &fields)
}

/// Classification metric suite (accuracy, precision, recall, F1, specificity,
/// balanced accuracy, MCC, Cohen's kappa).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=classification_metrics_output_dtype)]
fn pl_classification_metrics(inputs: &[Series]) -> PolarsResult<Series> {
    classification_metrics_fit(inputs)
}

// =============================================================================
// regression_metrics
// =============================================================================

const REGRESSION_FIELDS: [&str; 9] = [
    "mae",
    "mse",
    "rmse",
    "mape",
    "smape",
    "median_ae",
    "r2",
    "explained_variance",
    "max_error",
];

/// Output dtype of `regression_metrics`: struct{n: u32, mae, mse, rmse, mape, smape,
/// median_ae, r2, explained_variance, max_error}.
#[cfg(feature = "python")]
fn regression_metrics_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n".into(), DataType::UInt32)];
    fields.extend(
        REGRESSION_FIELDS
            .iter()
            .map(|f| Field::new((*f).into(), DataType::Float64)),
    );
    Ok(Field::new(
        "regression_metrics".into(),
        DataType::Struct(fields),
    ))
}

/// Read two f64 columns, dropping rows where either is null or NaN.
fn paired_rows(a: &Series, b: &Series) -> PolarsResult<(Vec<f64>, Vec<f64>)> {
    let a = super::inputs::as_f64(a)?;
    let b = super::inputs::as_f64(b)?;
    if a.len() != b.len() {
        return Err(polars_err!(ComputeError: "inputs must have equal length"));
    }
    Ok(a.iter()
        .zip(b.iter())
        .filter_map(|(x, y)| match (x, y) {
            (Some(x), Some(y)) if !x.is_nan() && !y.is_nan() => Some((x, y)),
            _ => None,
        })
        .unzip())
}

/// Public Rust-callable variant. Same input contract as the `pl_regression_metrics`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: y_true, `inputs[1]`: y_pred (f64, nullable).
///
/// scikit-learn `mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`,
/// `mean_absolute_percentage_error` (a fraction, not %), yardstick `smape` (a fraction),
/// `median_absolute_error`, `r2_score`, `explained_variance_score`, `max_error`. Rows
/// with a null or NaN value are dropped; no rows give NaN metrics and `n = 0`.
///
/// # Errors
/// Unequal lengths or infinite values.
pub fn regression_metrics_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (t, p) = paired_rows(&inputs[0], &inputs[1])?;
    let (n, vals) = if t.is_empty() {
        (0, [f64::NAN; 9])
    } else {
        let m = regression_metrics(&t, &p)
            .map_err(|e| polars_err!(ComputeError: "regression_metrics: {}", e))?;
        (
            m.n,
            [
                m.mae,
                m.mse,
                m.rmse,
                m.mape,
                m.smape,
                m.median_ae,
                m.r2,
                m.explained_variance,
                m.max_error,
            ],
        )
    };
    let mut fields = vec![Series::new("n".into(), &[n as u32])];
    fields.extend(
        REGRESSION_FIELDS
            .iter()
            .zip(vals)
            .map(|(f, v)| Series::new((*f).into(), &[v])),
    );
    struct_output("regression_metrics", &fields)
}

/// Regression metric suite (MAE, MSE, RMSE, MAPE, sMAPE, median AE, R², explained
/// variance, max error).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=regression_metrics_output_dtype)]
fn pl_regression_metrics(inputs: &[Series]) -> PolarsResult<Series> {
    regression_metrics_fit(inputs)
}

// =============================================================================
// Ranking
// =============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_ndcg_at_k` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: relevance (f64 >= 0, nullable). `inputs[1]`: score (f64, nullable).
/// `inputs[2]`: k (u32 scalar).
///
/// NDCG@k of one ranking, scikit-learn `ndcg_score([relevance], [score], k)` (tied
/// scores averaged). Rows with a null / NaN value are dropped; no rows give NaN.
///
/// # Errors
/// Unequal lengths, `k = 0`, or a negative / infinite relevance.
pub fn ndcg_at_k_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let k = super::inputs::as_u32(&inputs[2])?.get(0).unwrap_or(10) as usize;
    let (rel, score) = paired_rows(&inputs[0], &inputs[1])?;
    let v = if rel.is_empty() {
        f64::NAN
    } else {
        ndcg_at_k(&rel, &score, k).map_err(|e| polars_err!(ComputeError: "ndcg_at_k: {}", e))?
    };
    Ok(Series::new("ndcg_at_k".into(), &[v]))
}

/// NDCG@k of a single ranking.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_ndcg_at_k(inputs: &[Series]) -> PolarsResult<Series> {
    ndcg_at_k_fit(inputs)
}

const RANKING_FIELDS: [&str; 6] = ["ndcg", "map", "mrr", "precision", "recall", "hit_rate"];

/// Output dtype of `ranking_metrics`: struct{n_queries: u32, ndcg, map, mrr, precision,
/// recall, hit_rate}.
#[cfg(feature = "python")]
fn ranking_metrics_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("n_queries".into(), DataType::UInt32)];
    fields.extend(
        RANKING_FIELDS
            .iter()
            .map(|f| Field::new((*f).into(), DataType::Float64)),
    );
    Ok(Field::new(
        "ranking_metrics".into(),
        DataType::Struct(fields),
    ))
}

/// Public Rust-callable variant. Same input contract as the `pl_ranking_metrics`
/// expression shim.
///
/// # Input contract
/// `inputs[0]`: query id (String, nullable). `inputs[1]`: relevance (f64 >= 0).
/// `inputs[2]`: score (f64). `inputs[3]`: k (u32 scalar, default 10). `inputs[4]`:
/// min_relevance (f64 scalar, nullable: an item is relevant when its relevance is
/// `>= min_relevance`, else when it is `> 0`). `inputs[5]`: include_no_feedback (bool
/// scalar, default false: queries without a relevant item are skipped).
///
/// Per-query NDCG@k (scikit-learn), AP@k, reciprocal rank, precision@k, recall@k and
/// hit rate, averaged over queries (evidently). Rows with a null query, relevance or
/// score, or a NaN relevance / score, are dropped; no rows (or, without
/// `include_no_feedback`, no relevant item at all) give NaN metrics and `n_queries = 0`.
///
/// # Errors
/// Unequal lengths, `k = 0` or a negative relevance.
pub fn ranking_metrics_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let k = super::inputs::as_u32(&inputs[3])?.get(0).unwrap_or(10) as usize;
    let min_relevance = super::inputs::as_f64(&inputs[4])?.get(0);
    let include_no_feedback = inputs[5].bool()?.get(0).unwrap_or(false);
    let q = inputs[0].cast(&DataType::String)?;
    let q = q.str()?;
    let rel = super::inputs::as_f64(&inputs[1])?;
    let sc = super::inputs::as_f64(&inputs[2])?;
    if rel.len() != q.len() || sc.len() != q.len() {
        return Err(polars_err!(
            ComputeError: "query, relevance and score must have equal length"
        ));
    }
    let mut qs = Vec::with_capacity(q.len());
    let mut rs = Vec::with_capacity(q.len());
    let mut ss = Vec::with_capacity(q.len());
    for i in 0..q.len() {
        if let (Some(a), Some(r), Some(s)) = (q.get(i), rel.get(i), sc.get(i)) {
            if !r.is_nan() && !s.is_nan() {
                qs.push(a.to_string());
                rs.push(r);
                ss.push(s);
            }
        }
    }
    let opts = RankingOptions {
        k,
        min_relevance,
        include_no_feedback,
    };
    let relevant = |r: f64| match min_relevance {
        Some(m) => r >= m,
        None => r > 0.0,
    };
    let no_feedback = !include_no_feedback && !rs.iter().any(|&r| relevant(r));
    let (n, vals) = if qs.is_empty() || no_feedback {
        (0, [f64::NAN; 6])
    } else {
        let m = ranking_metrics(&qs, &rs, &ss, &opts)
            .map_err(|e| polars_err!(ComputeError: "ranking_metrics: {}", e))?;
        (
            m.n_queries,
            [m.ndcg, m.map, m.mrr, m.precision, m.recall, m.hit_rate],
        )
    };
    let mut fields = vec![Series::new("n_queries".into(), &[n as u32])];
    fields.extend(
        RANKING_FIELDS
            .iter()
            .zip(vals)
            .map(|(f, v)| Series::new((*f).into(), &[v])),
    );
    struct_output("ranking_metrics", &fields)
}

/// Ranking metric suite over queries (NDCG, MAP, MRR, precision, recall, hit rate @k).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=ranking_metrics_output_dtype)]
fn pl_ranking_metrics(inputs: &[Series]) -> PolarsResult<Series> {
    ranking_metrics_fit(inputs)
}
