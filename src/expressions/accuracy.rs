//! Predictive accuracy indexes (RMS §4.5, §10.8) wrapping
//! `anofox_regression::diagnostics::accuracy` (crate 0.12.2): `concordance` (C, Dxy,
//! Goodman–Kruskal gamma, Kendall tau-a and the pair counts of an ordered response),
//! `rcorr_cens` (Harrell's C for right-censored data), `lrm_stats` (the `stats` vector of
//! a binary `rms::lrm` fit from its linear predictor), `val_prob` (`rms::val.prob`),
//! `gini_md` (`Hmisc::GiniMd`), `r2_measures` / `nagelkerke_r2` (elementwise, on model
//! LR chi-square statistics) and `effective_sample_size`.
//!
//! The binary ROC area of `Hmisc::somers2` and the weighted Brier score are exposed
//! through `auc` and `brier_score` in `evaluation.rs`, so each quantity has one name.
//!
//! Every input is read as f64; rows with a null or non-finite value are dropped (as
//! upstream does for non-finite values). Too few usable rows give NaN fields.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;

use anofox_regression::diagnostics::accuracy::{
    concordance, effective_sample_size, gini_md, lrm_stats, nagelkerke_r2, r2_measures, rcorr_cens,
    val_prob, AccuracyError,
};

use super::evaluation::{elementwise3, optional_weights};
use crate::expressions::output_types::struct_output;

/// Usable rows: one vector per input column, plus the matching weights (if any).
type FiniteRows = (Vec<Vec<f64>>, Option<Vec<f64>>);

/// Read `k` equal-length f64 columns plus optional weights, keeping rows where every
/// value (and the weight) is non-null and finite.
fn finite_rows(cols: &[&Series], weights: &Series) -> PolarsResult<FiniteRows> {
    let cas: Vec<Float64Chunked> = cols
        .iter()
        .map(|s| super::inputs::as_f64(s))
        .collect::<PolarsResult<_>>()?;
    let w = optional_weights(weights)?;
    let n = cas[0].len();
    if cas.iter().any(|c| c.len() != n) || w.as_ref().is_some_and(|w| w.len() != n) {
        return Err(polars_err!(ComputeError: "inputs must have equal length"));
    }
    let mut out = vec![Vec::with_capacity(n); cas.len()];
    let mut wo = w.as_ref().map(|_| Vec::with_capacity(n));
    'rows: for i in 0..n {
        let mut row = Vec::with_capacity(cas.len());
        for c in &cas {
            match c.get(i) {
                Some(v) if v.is_finite() => row.push(v),
                _ => continue 'rows,
            }
        }
        if let (Some(w), Some(wo)) = (w.as_ref(), wo.as_mut()) {
            match w.get(i) {
                Some(v) => wo.push(v),
                None => continue 'rows,
            }
        }
        for (o, v) in out.iter_mut().zip(row) {
            o.push(v);
        }
    }
    Ok((out, wo))
}

/// Map an upstream error: invalid input is a `ComputeError`, too little data is `None`
/// (NaN fields).
fn soft<T>(r: Result<T, AccuracyError>, what: &str) -> PolarsResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(AccuracyError::TooFew(_)) | Err(AccuracyError::NoPairs) => Ok(None),
        Err(e) => Err(polars_err!(ComputeError: "{}: {}", what, e)),
    }
}

// =============================================================================
// concordance
// =============================================================================

const CONCORDANCE_FIELDS: [&str; 9] = [
    "c",
    "dxy",
    "gamma",
    "tau_a",
    "concordant",
    "discordant",
    "tied_x",
    "tied_y",
    "tied_xy",
];

/// Output dtype of `concordance`: struct{c, dxy, gamma, tau_a, concordant, discordant,
/// tied_x, tied_y, tied_xy, n: u32}.
#[cfg(feature = "python")]
fn concordance_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = CONCORDANCE_FIELDS
        .iter()
        .map(|f| Field::new((*f).into(), DataType::Float64))
        .collect();
    fields.push(Field::new("n".into(), DataType::UInt32));
    Ok(Field::new("concordance".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_concordance` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: y (ordered response, f64). `inputs[1]`: prediction (f64; larger is
/// expected with larger `y`). `inputs[2]`: case weights (f64; an all-null column means
/// unweighted).
///
/// Pair counts over pairs with different `y`, weighted by `w_i w_j`
/// (`survival::concordancefit`), with `c = (concordant + tied_x / 2) / (concordant +
/// discordant + tied_x)`, Somers' `dxy = 2 (c - 1/2)`, Goodman–Kruskal `gamma` and
/// Kendall `tau_a`. `n` counts the usable rows.
///
/// # Errors
/// Unequal lengths or invalid (negative / non-finite) weights.
pub fn concordance_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let (rows, w) = finite_rows(&[&inputs[0], &inputs[1]], &inputs[2])?;
    let (y, x) = (&rows[0], &rows[1]);
    let r = soft(concordance(x, y, w.as_deref()), "concordance")?;
    let vals = match r {
        Some(c) if c.comparable() > 0.0 => [
            c.c(),
            c.dxy(),
            c.gamma(),
            c.tau_a(),
            c.concordant,
            c.discordant,
            c.tied_x,
            c.tied_y,
            c.tied_xy,
        ],
        Some(c) => [
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            c.concordant,
            c.discordant,
            c.tied_x,
            c.tied_y,
            c.tied_xy,
        ],
        None => [f64::NAN; 9],
    };
    let mut fields: Vec<Series> = CONCORDANCE_FIELDS
        .iter()
        .zip(vals)
        .map(|(f, v)| Series::new((*f).into(), &[v]))
        .collect();
    fields.push(Series::new("n".into(), &[y.len() as u32]));
    struct_output("concordance", &fields)
}

/// Concordance (C, Dxy, gamma, tau-a) of a prediction with an ordered response.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=concordance_output_dtype)]
fn pl_concordance(inputs: &[Series]) -> PolarsResult<Series> {
    concordance_fit(inputs)
}

// =============================================================================
// rcorr_cens
// =============================================================================

/// Output dtype of `rcorr_cens`: struct{c, dxy, sd, n: u32, missing: u32, uncensored:
/// u32, relevant_pairs, concordant, uncertain}.
#[cfg(feature = "python")]
fn rcorr_cens_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let f = |n: &str| Field::new(n.into(), DataType::Float64);
    let u = |n: &str| Field::new(n.into(), DataType::UInt32);
    let fields = vec![
        f("c"),
        f("dxy"),
        f("sd"),
        u("n"),
        u("missing"),
        u("uncensored"),
        f("relevant_pairs"),
        f("concordant"),
        f("uncertain"),
    ];
    Ok(Field::new("rcorr_cens".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_rcorr_cens` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: time (f64). `inputs[1]`: event (0/1 or bool). `inputs[2]`: prediction
/// (f64; larger = longer survival).
///
/// `Hmisc::rcorr.cens(x, Surv(time, event))`: Harrell's C, `Dxy` and its standard
/// deviation `sd`, and the pair counts (ordered pairs, as R reports them). Null rows
/// are dropped here; upstream drops non-finite rows and reports them in `missing`.
///
/// # Errors
/// Unequal lengths or an event value other than 0 / 1.
pub fn rcorr_cens_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let t = super::inputs::as_f64(&inputs[0])?;
    let e = super::inputs::as_f64(&inputs[1])?;
    let x = super::inputs::as_f64(&inputs[2])?;
    let n = t.len();
    if e.len() != n || x.len() != n {
        return Err(polars_err!(ComputeError: "time, event and prediction must have equal length"));
    }
    let (mut tv, mut ev, mut xv) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (Some(ti), Some(ei), Some(xi)) = (t.get(i), e.get(i), x.get(i)) else {
            continue;
        };
        let b = if ei == 1.0 {
            true
        } else if ei == 0.0 {
            false
        } else {
            return Err(polars_err!(
                ComputeError: "event must be boolean or 0/1 (1 = event, 0 = censored), got {}", ei
            ));
        };
        tv.push(ti);
        ev.push(b);
        xv.push(xi);
    }
    let r = soft(rcorr_cens(&xv, &tv, &ev), "rcorr_cens")?;
    let nan = f64::NAN;
    let (c, dxy, sd, nn, miss, unc, rel, conc, unce) = match r {
        Some(r) => (
            r.c,
            r.dxy,
            r.sd,
            r.n as u32,
            r.missing as u32,
            r.uncensored as u32,
            r.relevant_pairs,
            r.concordant,
            r.uncertain,
        ),
        None => (nan, nan, nan, 0, 0, 0, nan, nan, nan),
    };
    struct_output(
        "rcorr_cens",
        &[
            Series::new("c".into(), &[c]),
            Series::new("dxy".into(), &[dxy]),
            Series::new("sd".into(), &[sd]),
            Series::new("n".into(), &[nn]),
            Series::new("missing".into(), &[miss]),
            Series::new("uncensored".into(), &[unc]),
            Series::new("relevant_pairs".into(), &[rel]),
            Series::new("concordant".into(), &[conc]),
            Series::new("uncertain".into(), &[unce]),
        ],
    )
}

/// Harrell's C for right-censored data (`Hmisc::rcorr.cens`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rcorr_cens_output_dtype)]
fn pl_rcorr_cens(inputs: &[Series]) -> PolarsResult<Series> {
    rcorr_cens_fit(inputs)
}

// =============================================================================
// lrm_stats
// =============================================================================

const LRM_FIELDS: [&str; 18] = [
    "sum_weights",
    "model_lr",
    "df",
    "p_value",
    "c",
    "dxy",
    "gamma",
    "tau_a",
    "r2",
    "r2_n",
    "r2_adj",
    "r2_ess",
    "r2_adj_ess",
    "effective_sample_size",
    "brier",
    "g",
    "gr",
    "gp",
];

/// Output dtype of `lrm_stats`: struct{obs: u32, sum_weights, model_lr, df, p_value, c,
/// dxy, gamma, tau_a, r2, r2_n, r2_adj, r2_ess, r2_adj_ess, effective_sample_size,
/// brier, g, gr, gp}.
#[cfg(feature = "python")]
fn lrm_stats_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("obs".into(), DataType::UInt32)];
    fields.extend(
        LRM_FIELDS
            .iter()
            .map(|f| Field::new((*f).into(), DataType::Float64)),
    );
    Ok(Field::new("lrm_stats".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_lrm_stats` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: y (0/1). `inputs[1]`: linear predictor (f64, with intercept, at the
/// MLE). `inputs[2]`: case weights (f64; all-null = unweighted). `inputs[3]`: df (f64
/// scalar, the model d.f. excluding the intercept).
///
/// The `stats` vector of a binary `rms::lrm` fit: `model_lr` (null minus model
/// deviance) with its chi-square `p_value`, the rank indexes `c`, `dxy`, `gamma`,
/// `tau_a`, Nagelkerke `r2`, the `Hmisc::R2Measures` `r2_n` (`R2(n)`), `r2_adj`
/// (`R2(p,n)`), `r2_ess` (`R2(m)`), `r2_adj_ess` (`R2(p,m)`) with the effective sample
/// size `m`, the `brier` score and the g-indexes `g`, `gr`, `gp`. Fewer than 2 rows
/// give NaN.
///
/// # Errors
/// Unequal lengths, a response other than 0 / 1, or invalid weights.
pub fn lrm_stats_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let df = super::inputs::as_f64(&inputs[3])?
        .get(0)
        .unwrap_or(f64::NAN);
    let (rows, w) = finite_rows(&[&inputs[0], &inputs[1]], &inputs[2])?;
    let (y, lp) = (&rows[0], &rows[1]);
    let r = soft(lrm_stats(y, lp, w.as_deref(), df), "lrm_stats")?;
    let (obs, vals) = match r {
        Some(s) => {
            let m = s.r2_measures;
            (
                s.obs as u32,
                [
                    s.sum_weights,
                    s.model_lr,
                    s.df,
                    s.p_value,
                    s.c,
                    s.dxy,
                    s.gamma,
                    s.tau_a,
                    s.r2,
                    m.r2,
                    m.r2_adj,
                    m.r2_ess.unwrap_or(f64::NAN),
                    m.r2_adj_ess.unwrap_or(f64::NAN),
                    s.effective_sample_size,
                    s.brier,
                    s.g,
                    s.gr,
                    s.gp,
                ],
            )
        }
        None => (y.len() as u32, [f64::NAN; 18]),
    };
    let mut fields = vec![Series::new("obs".into(), &[obs])];
    fields.extend(
        LRM_FIELDS
            .iter()
            .zip(vals)
            .map(|(f, v)| Series::new((*f).into(), &[v])),
    );
    struct_output("lrm_stats", &fields)
}

/// `rms::lrm` statistics of a binary model from its linear predictor.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=lrm_stats_output_dtype)]
fn pl_lrm_stats(inputs: &[Series]) -> PolarsResult<Series> {
    lrm_stats_fit(inputs)
}

// =============================================================================
// val_prob
// =============================================================================

const VAL_PROB_FIELDS: [&str; 18] = [
    "dxy",
    "c",
    "r2",
    "d",
    "d_chisq",
    "d_p",
    "u",
    "u_chisq",
    "u_p",
    "q",
    "brier",
    "intercept",
    "slope",
    "emax",
    "e90",
    "eavg",
    "s_z",
    "s_p",
];

/// Output dtype of `val_prob`: struct of 18 Float64 fields plus `n: u32`.
#[cfg(feature = "python")]
fn val_prob_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = VAL_PROB_FIELDS
        .iter()
        .map(|f| Field::new((*f).into(), DataType::Float64))
        .collect();
    fields.push(Field::new("n".into(), DataType::UInt32));
    Ok(Field::new("val_prob".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_val_prob` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: y (0/1). `inputs[1]`: predicted probability (f64).
///
/// `rms::val.prob(p, y, pl = FALSE)`: Somers' `dxy`, `c`, Nagelkerke `r2`, the
/// discrimination index `d` with its chi-square and p-value, the unreliability index
/// `u` with its chi-square and p-value, the quality index `q`, `brier`, the logistic
/// calibration `intercept` and `slope`, the absolute calibration errors `emax`, `e90`,
/// `eavg` of the lowess calibration curve and Spiegelhalter's `s_z` / `s_p`. `n` is
/// the number of usable rows. Fewer than 2 rows give NaN.
///
/// # Errors
/// Unequal lengths or a response other than 0 / 1.
pub fn val_prob_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let y = super::inputs::as_f64(&inputs[0])?;
    let p = super::inputs::as_f64(&inputs[1])?;
    if y.len() != p.len() {
        return Err(polars_err!(ComputeError: "y and prob must have equal length"));
    }
    let (yv, pv): (Vec<f64>, Vec<f64>) = y
        .iter()
        .zip(p.iter())
        .filter_map(|(a, b)| match (a, b) {
            (Some(a), Some(b)) if a.is_finite() && !b.is_nan() => Some((a, b)),
            _ => None,
        })
        .unzip();
    let r = soft(val_prob(&pv, &yv), "val_prob")?;
    let vals = match r {
        Some(v) => [
            v.dxy,
            v.c,
            v.r2,
            v.d,
            v.d_chisq,
            v.d_p,
            v.u,
            v.u_chisq,
            v.u_p,
            v.q,
            v.brier,
            v.intercept,
            v.slope,
            v.emax,
            v.e90,
            v.eavg,
            v.s_z,
            v.s_p,
        ],
        None => [f64::NAN; 18],
    };
    let mut fields: Vec<Series> = VAL_PROB_FIELDS
        .iter()
        .zip(vals)
        .map(|(f, v)| Series::new((*f).into(), &[v]))
        .collect();
    fields.push(Series::new("n".into(), &[yv.len() as u32]));
    struct_output("val_prob", &fields)
}

/// External validation of predicted probabilities (`rms::val.prob`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=val_prob_output_dtype)]
fn pl_val_prob(inputs: &[Series]) -> PolarsResult<Series> {
    val_prob_fit(inputs)
}

// =============================================================================
// gini_md, effective_sample_size
// =============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_gini_md` expression
/// shim.
///
/// # Input contract
/// `inputs[0]`: x (f64, nullable).
///
/// Gini's mean difference `sum_{i != j} |x_i - x_j| / (n (n - 1))` (`Hmisc::GiniMd`);
/// the g-index when `x` is a linear predictor. Null / non-finite values are dropped;
/// fewer than 2 values give NaN.
pub fn gini_md_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let x = super::inputs::as_f64(&inputs[0])?;
    let v: Vec<f64> = x.iter().flatten().filter(|v| v.is_finite()).collect();
    Ok(Series::new("gini_md".into(), &[gini_md(&v)]))
}

/// Gini's mean difference (`Hmisc::GiniMd`).
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_gini_md(inputs: &[Series]) -> PolarsResult<Series> {
    gini_md_fit(inputs)
}

/// Public Rust-callable variant. Same input contract as the
/// `pl_effective_sample_size` expression shim.
///
/// # Input contract
/// `inputs[0]`: category frequencies (f64 >= 0, one row per category, nullable).
///
/// `n (1 - sum P_k^3)` with `n = sum freq` and `P_k = freq_k / n` (RMS §4.5; `3 n1 n0 / n`
/// for a binary response). Nulls are dropped; no positive total gives NaN.
pub fn effective_sample_size_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let f = super::inputs::as_f64(&inputs[0])?;
    let v: Vec<f64> = f.iter().flatten().collect();
    let n: f64 = v.iter().sum();
    let out = if n > 0.0 && v.iter().all(|x| x.is_finite() && *x >= 0.0) {
        effective_sample_size(n, &v)
    } else {
        f64::NAN
    };
    Ok(Series::new("effective_sample_size".into(), &[out]))
}

/// Effective sample size of an ordinal / binary response from its category frequencies.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_effective_sample_size(inputs: &[Series]) -> PolarsResult<Series> {
    effective_sample_size_fit(inputs)
}

// =============================================================================
// nagelkerke_r2, r2_measures (elementwise)
// =============================================================================

/// Public Rust-callable variant. Same input contract as the `pl_nagelkerke_r2`
/// expression shim.
///
/// # Input contract
/// `inputs[0..3]`: lr (model LR chi-square), null_deviance, n (f64, each length 1 or n).
///
/// `(1 - exp(-lr/n)) / (1 - exp(-null_deviance/n))` (as `rms::lrm`).
pub fn nagelkerke_r2_fit(inputs: &[Series]) -> PolarsResult<Series> {
    elementwise3("nagelkerke_r2", &inputs[0..3], nagelkerke_r2)
}

/// Nagelkerke R² from the model LR chi-square and the null deviance.
#[cfg(feature = "python")]
#[polars_expr(output_type=Float64)]
fn pl_nagelkerke_r2(inputs: &[Series]) -> PolarsResult<Series> {
    nagelkerke_r2_fit(inputs)
}

/// Output dtype of `r2_measures`: struct{r2, r2_adj, r2_ess, r2_adj_ess}.
#[cfg(feature = "python")]
fn r2_measures_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = ["r2", "r2_adj", "r2_ess", "r2_adj_ess"]
        .iter()
        .map(|f| Field::new((*f).into(), DataType::Float64))
        .collect();
    Ok(Field::new("r2_measures".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant. Same input contract as the `pl_r2_measures`
/// expression shim.
///
/// # Input contract
/// `inputs[0..4]`: lr (model LR chi-square), p (its d.f.), n (observations), ess
/// (effective sample size, nullable) — f64, each length 1 or n.
///
/// `Hmisc::R2Measures(lr, p, n, ess)`: Maddala / Cox–Snell `r2 = 1 - exp(-lr/n)`,
/// `r2_adj = 1 - exp(-max(lr - p, 0)/n)`, and the same with the effective sample size
/// (`r2_ess`, `r2_adj_ess`; null without `ess`, NaN when `ess == n` as R). A null
/// `lr` / `p` / `n` gives a null row.
pub fn r2_measures_fit(inputs: &[Series]) -> PolarsResult<Series> {
    let cas: Vec<Float64Chunked> = inputs[0..4]
        .iter()
        .map(super::inputs::as_f64)
        .collect::<PolarsResult<_>>()?;
    let n = cas.iter().map(|c| c.len()).max().unwrap_or(0);
    if cas.iter().any(|c| c.len() != 1 && c.len() != n) {
        return Err(polars_err!(ComputeError: "r2_measures: arguments must have equal length"));
    }
    let get = |c: &Float64Chunked, i: usize| if c.len() == 1 { c.get(0) } else { c.get(i) };
    let mut cols: [Vec<Option<f64>>; 4] = Default::default();
    for i in 0..n {
        let row = match (get(&cas[0], i), get(&cas[1], i), get(&cas[2], i)) {
            (Some(lr), Some(p), Some(nn)) => {
                let m = r2_measures(lr, p, nn, get(&cas[3], i));
                [Some(m.r2), Some(m.r2_adj), m.r2_ess, m.r2_adj_ess]
            }
            _ => [None; 4],
        };
        for (c, v) in cols.iter_mut().zip(row) {
            c.push(v);
        }
    }
    let [a, b, c, d] = cols;
    let fields = [
        Series::new("r2".into(), a),
        Series::new("r2_adj".into(), b),
        Series::new("r2_ess".into(), c),
        Series::new("r2_adj_ess".into(), d),
    ];
    StructChunked::from_series("r2_measures".into(), n, fields.iter()).map(|ca| ca.into_series())
}

/// `Hmisc::R2Measures`: R² variants from a model LR chi-square.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=r2_measures_output_dtype)]
fn pl_r2_measures(inputs: &[Series]) -> PolarsResult<Series> {
    r2_measures_fit(inputs)
}
