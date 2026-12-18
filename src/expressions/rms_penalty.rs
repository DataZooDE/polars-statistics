//! rms-style penalized models: `ols(penalty =)` / `lrm(penalty =)` with
//! separate penalties for simple, nonlinear, interaction and nonlinear
//! interaction columns, and `pentrace` over a grid of them, backed by
//! `anofox_regression::solvers::{penalty_matrix, penalized_ols, pentrace}`.
//!
//! The term structure comes from `ps.Terms.rms_kwargs()`; the design columns
//! are reordered into upstream's `TermMap` order (main effects first) before
//! the fit, and the coefficients are mapped back to the formula's order.

use anofox_regression::solvers::{
    effective_df_by_term, penalized_ols, penalty_grid, penalty_matrix, pentrace, pentrace_ols,
    OrdinalLink, OrdinalRegressor, PenaltySpec, PentraceCriterion,
};
use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::rms::{complete_cases, rms_terms, RmsTermKwargs, RmsTerms};

/// The design in `TermMap` order, the term map, and the categorical terms in
/// `TermMap` numbering.
struct PenaltySetup {
    x: Mat<f64>,
    y: Col<f64>,
    terms: RmsTerms,
    categorical: Vec<usize>,
}

fn setup(
    inputs: &[Series],
    spec: &RmsTermKwargs,
    categorical_terms: &[usize],
    model: &str,
    what: &str,
) -> PolarsResult<PenaltySetup> {
    let err = |m: String| polars_err!(ComputeError: "{}: {}", what, m);
    if inputs.len() < 2 {
        return Err(err("expected y and at least one x column".into()));
    }
    if !matches!(model, "ols" | "logistic") {
        return Err(err(format!(
            "unknown model '{model}' (expected 'ols' or 'logistic')"
        )));
    }
    let p = inputs.len() - 1;
    let terms = rms_terms(spec, p).map_err(err)?;
    let (x, y) = complete_cases(inputs)?;
    if model == "logistic" && (0..y.nrows()).any(|i| y[i] != 0.0 && y[i] != 1.0) {
        return Err(err("model='logistic' needs a 0 / 1 response".into()));
    }
    let xt = Mat::from_fn(x.nrows(), p, |i, k| x[(i, terms.perm[k])]);
    let mut categorical = Vec::with_capacity(categorical_terms.len());
    for &t in categorical_terms {
        let k = terms
            .term_index
            .iter()
            .position(|&f| f == t)
            .ok_or_else(|| err(format!("categorical term {t} is not a term")))?;
        categorical.push(k);
    }
    Ok(PenaltySetup {
        x: xt,
        y,
        terms,
        categorical,
    })
}

/// Coefficients in `TermMap` order (intercept first) back to design order.
fn to_design(terms: &RmsTerms, intercept: f64, slopes: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; slopes.len() + 1];
    out[0] = intercept;
    for (k, &d) in terms.perm.iter().enumerate() {
        out[1 + d] = slopes[k];
    }
    out
}

/// Diagonal of a `TermMap`-ordered covariance (intercept first) in design
/// order.
fn diag_to_design(terms: &RmsTerms, v: &Mat<f64>) -> Vec<f64> {
    let slopes: Vec<f64> = (0..terms.perm.len()).map(|k| v[(k + 1, k + 1)]).collect();
    to_design(terms, v[(0, 0)], &slopes)
        .into_iter()
        .map(f64::sqrt)
        .collect()
}

/// Per formula term: its effective degrees of freedom.
fn df_by_formula_term(terms: &RmsTerms, diag: &Col<f64>) -> Vec<f64> {
    let by_tm = effective_df_by_term(&terms.map, diag);
    let mut out = vec![f64::NAN; terms.names.len()];
    for (t, &v) in by_tm.iter().enumerate() {
        out[terms.term_index[t]] = v;
    }
    out
}

fn criterion(name: &str) -> Result<PentraceCriterion, String> {
    match name.to_ascii_lowercase().as_str() {
        "aic_c" | "aicc" => Ok(PentraceCriterion::CorrectedAic),
        "aic" => Ok(PentraceCriterion::Aic),
        "bic" => Ok(PentraceCriterion::Bic),
        other => Err(format!(
            "unknown criterion '{other}' (expected 'aic_c', 'aic' or 'bic')"
        )),
    }
}

fn check_penalty(v: f64, what: &str) -> PolarsResult<()> {
    if !(v.is_finite() && v >= 0.0) {
        return Err(
            polars_err!(ComputeError: "{}: penalties must be finite and >= 0, got {}", what, v),
        );
    }
    Ok(())
}

fn list_f64(name: &str, v: Vec<f64>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

fn list_str(name: &str, v: Vec<String>) -> Series {
    let inner = Series::new("item".into(), v);
    Series::new(name.into(), [inner])
}

// ============================================================================
// Penalized fit
// ============================================================================

/// Kwargs of `pl_rms_penalized`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct RmsPenalizedKwargs {
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// Penalty of linear main-effect columns (and categorical dummies).
    pub simple: f64,
    /// Penalty of nonlinear columns (default: `simple`).
    pub nonlinear: Option<f64>,
    /// Penalty of linear interaction columns (default: `nonlinear`).
    pub interaction: Option<f64>,
    /// Penalty of nonlinear interaction columns (default: `interaction`).
    pub nonlinear_interaction: Option<f64>,
    /// Formula positions of the categorical terms.
    pub categorical_terms: Vec<usize>,
    /// Term structure.
    #[serde(flatten)]
    pub terms: RmsTermKwargs,
}

impl Default for RmsPenalizedKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            simple: 0.0,
            nonlinear: None,
            interaction: None,
            nonlinear_interaction: None,
            categorical_terms: Vec::new(),
            terms: RmsTermKwargs::default(),
        }
    }
}

/// A penalized fit in design order.
struct PenalizedFit {
    coefficients: Vec<f64>,
    se: Vec<f64>,
    se_sandwich: Vec<f64>,
    effective_df: f64,
    effective_df_term: Vec<f64>,
    lr_chi_square: f64,
    r_squared: Option<f64>,
    sigma: Option<f64>,
}

fn penalized_fit(s: &PenaltySetup, model: &str, spec: &PenaltySpec) -> Option<PenalizedFit> {
    let pm = penalty_matrix(&s.x, &s.terms.map, &s.categorical, spec).ok()?;
    if model == "ols" {
        let f = penalized_ols(&s.x, &s.y, &pm).ok()?;
        let slopes: Vec<f64> = (1..f.coefficients.nrows())
            .map(|j| f.coefficients[j])
            .collect();
        let diag = Col::from_fn(slopes.len(), |j| f.effective_df_diagonal[j + 1]);
        Some(PenalizedFit {
            coefficients: to_design(&s.terms, f.coefficients[0], &slopes),
            se: diag_to_design(&s.terms, &f.vcov),
            se_sandwich: diag_to_design(&s.terms, &f.vcov_sandwich),
            effective_df: f.effective_df,
            effective_df_term: df_by_formula_term(&s.terms, &diag),
            lr_chi_square: f.lr_chisq,
            r_squared: Some(f.r_squared),
            sigma: Some(f.sigma),
        })
    } else {
        let f = OrdinalRegressor::builder()
            .link(OrdinalLink::Logistic)
            .penalty_matrix(pm)
            .build()
            .fit(&s.x, &s.y)
            .ok()?;
        let slopes: Vec<f64> = f.coefficients().iter().copied().collect();
        let diag = f.effective_df_diagonal();
        Some(PenalizedFit {
            coefficients: to_design(&s.terms, f.intercepts()[0], &slopes),
            se: diag_to_design(&s.terms, &f.vcov()),
            se_sandwich: diag_to_design(&s.terms, &f.vcov_sandwich()),
            effective_df: f.effective_df(),
            effective_df_term: df_by_formula_term(&s.terms, &diag),
            lr_chi_square: f.lr_chisq(),
            r_squared: None,
            sigma: None,
        })
    }
}

/// Output dtype of `pl_rms_penalized`.
#[cfg(feature = "python")]
fn rms_penalized_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    Ok(Field::new(
        "rms_penalized".into(),
        DataType::Struct(vec![
            Field::new("coefficients".into(), list(DataType::Float64)),
            Field::new("se".into(), list(DataType::Float64)),
            Field::new("se_sandwich".into(), list(DataType::Float64)),
            Field::new("term".into(), list(DataType::String)),
            Field::new("effective_df_term".into(), list(DataType::Float64)),
            Field::new("effective_df".into(), DataType::Float64),
            Field::new("lr_chi_square".into(), DataType::Float64),
            Field::new("aic".into(), DataType::Float64),
            Field::new("r_squared".into(), DataType::Float64),
            Field::new("sigma".into(), DataType::Float64),
            Field::new("n_observations".into(), DataType::UInt32),
        ]),
    ))
}

/// Public Rust-callable variant of `ps.rms_penalized`.
///
/// Input contract: `inputs[0]` = y, `inputs[1..]` = the design columns of
/// `kwargs.terms`. `coefficients`, `se` (penalized information) and
/// `se_sandwich` are intercept first in design order; `effective_df_term`
/// follows the formula's terms; `aic` is `LR χ² − 2 · effective df`. A
/// failed fit gives empty lists and NaN.
pub fn rms_penalized_fit(inputs: &[Series], kwargs: &RmsPenalizedKwargs) -> PolarsResult<Series> {
    let what = "rms_penalized";
    for v in [
        Some(kwargs.simple),
        kwargs.nonlinear,
        kwargs.interaction,
        kwargs.nonlinear_interaction,
    ]
    .into_iter()
    .flatten()
    {
        check_penalty(v, what)?;
    }
    let model = kwargs.model.to_ascii_lowercase();
    let s = setup(
        inputs,
        &kwargs.terms,
        &kwargs.categorical_terms,
        &model,
        what,
    )?;
    let spec = PenaltySpec::uniform(kwargs.simple)
        .nonlinear(kwargs.nonlinear)
        .interaction(kwargs.interaction)
        .nonlinear_interaction(kwargs.nonlinear_interaction);
    let n = s.x.nrows();
    let fit = penalized_fit(&s, &model, &spec);
    let nan = f64::NAN;
    let fields = [
        list_f64(
            "coefficients",
            fit.as_ref().map_or(vec![], |f| f.coefficients.clone()),
        ),
        list_f64("se", fit.as_ref().map_or(vec![], |f| f.se.clone())),
        list_f64(
            "se_sandwich",
            fit.as_ref().map_or(vec![], |f| f.se_sandwich.clone()),
        ),
        list_str("term", kwargs.terms.term_names.clone()),
        list_f64(
            "effective_df_term",
            fit.as_ref().map_or(vec![], |f| f.effective_df_term.clone()),
        ),
        Series::new(
            "effective_df".into(),
            [fit.as_ref().map_or(nan, |f| f.effective_df)],
        ),
        Series::new(
            "lr_chi_square".into(),
            [fit.as_ref().map_or(nan, |f| f.lr_chi_square)],
        ),
        Series::new(
            "aic".into(),
            [fit.as_ref()
                .map_or(nan, |f| f.lr_chi_square - 2.0 * f.effective_df)],
        ),
        Series::new("r_squared".into(), [fit.as_ref().and_then(|f| f.r_squared)]),
        Series::new("sigma".into(), [fit.as_ref().and_then(|f| f.sigma)]),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("rms_penalized".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// Penalized OLS / lrm (rms `penalty =`). inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=rms_penalized_output_dtype)]
fn pl_rms_penalized(inputs: &[Series], kwargs: RmsPenalizedKwargs) -> PolarsResult<Series> {
    rms_penalized_fit(inputs, &kwargs)
}

// ============================================================================
// pentrace
// ============================================================================

/// Kwargs of `pl_pentrace`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct PentraceKwargs {
    /// `"ols"` or `"logistic"`.
    pub model: String,
    /// Values of the simple penalty.
    pub simple: Vec<f64>,
    /// Values of the nonlinear penalty (empty: falls back to `simple`).
    pub nonlinear: Vec<f64>,
    /// Values of the interaction penalty (empty: falls back).
    pub interaction: Vec<f64>,
    /// Values of the nonlinear interaction penalty (empty: falls back).
    pub nonlinear_interaction: Vec<f64>,
    /// `"aic_c"` (rms default), `"aic"` or `"bic"`.
    pub criterion: String,
    /// Formula positions of the categorical terms.
    pub categorical_terms: Vec<usize>,
    /// Term structure.
    #[serde(flatten)]
    pub terms: RmsTermKwargs,
}

impl Default for PentraceKwargs {
    fn default() -> Self {
        Self {
            model: "ols".into(),
            simple: Vec::new(),
            nonlinear: Vec::new(),
            interaction: Vec::new(),
            nonlinear_interaction: Vec::new(),
            criterion: "aic_c".into(),
            categorical_terms: Vec::new(),
            terms: RmsTermKwargs::default(),
        }
    }
}

/// Output dtype of `pl_pentrace`.
#[cfg(feature = "python")]
fn pentrace_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let list = |t: DataType| DataType::List(Box::new(t));
    let mut fields: Vec<Field> = [
        "simple",
        "nonlinear",
        "interaction",
        "nonlinear_interaction",
        "df",
        "lr_chi_square",
        "aic",
        "bic",
        "aic_c",
    ]
    .iter()
    .map(|f| Field::new((*f).into(), list(DataType::Float64)))
    .collect();
    fields.push(Field::new("best".into(), DataType::UInt32));
    fields.push(Field::new(
        "best_coefficients".into(),
        list(DataType::Float64),
    ));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("pentrace".into(), DataType::Struct(fields)))
}

/// Public Rust-callable variant of `ps.pentrace`.
///
/// Input contract as [`rms_penalized_fit`]. Fits the model at every
/// combination of the penalty values (rms's `expand.grid` with
/// `complex.more`), one row each with the resolved penalties, effective
/// d.f., LR χ², AIC, BIC and corrected AIC; `best` is the 0-based row that
/// maximises `criterion`, and `best_coefficients` its fit (intercept first,
/// design order). A failed trace gives empty lists.
pub fn pentrace_fit(inputs: &[Series], kwargs: &PentraceKwargs) -> PolarsResult<Series> {
    let what = "pentrace";
    let crit =
        criterion(&kwargs.criterion).map_err(|e| polars_err!(ComputeError: "{}: {}", what, e))?;
    for v in kwargs
        .simple
        .iter()
        .chain(&kwargs.nonlinear)
        .chain(&kwargs.interaction)
        .chain(&kwargs.nonlinear_interaction)
    {
        check_penalty(*v, what)?;
    }
    let model = kwargs.model.to_ascii_lowercase();
    let s = setup(
        inputs,
        &kwargs.terms,
        &kwargs.categorical_terms,
        &model,
        what,
    )?;
    let grid = penalty_grid(
        &kwargs.simple,
        &kwargs.nonlinear,
        &kwargs.interaction,
        &kwargs.nonlinear_interaction,
    );
    let n = s.x.nrows();
    let traced = if model == "ols" {
        pentrace_ols(&s.x, &s.y, &s.terms.map, &s.categorical, &grid, crit)
            .ok()
            .map(|t| {
                let c = &t.best_fit.coefficients;
                let slopes: Vec<f64> = (1..c.nrows()).map(|j| c[j]).collect();
                (t.rows, t.best, to_design(&s.terms, c[0], &slopes))
            })
    } else {
        pentrace(
            &s.x,
            &s.y,
            &s.terms.map,
            &s.categorical,
            &grid,
            OrdinalLink::Logistic,
            crit,
        )
        .ok()
        .map(|t| {
            let f = &t.best_fit;
            let slopes: Vec<f64> = f.coefficients().iter().copied().collect();
            (
                t.rows,
                t.best,
                to_design(&s.terms, f.intercepts()[0], &slopes),
            )
        })
    };
    let (rows, best, best_coef) = traced.unwrap_or_default();
    let col = |f: fn(&anofox_regression::solvers::PentraceRow) -> f64| {
        rows.iter().map(f).collect::<Vec<f64>>()
    };
    let resolved = |k: usize| {
        rows.iter()
            .map(|r| r.penalty.resolved()[k])
            .collect::<Vec<f64>>()
    };
    let fields = [
        list_f64("simple", resolved(0)),
        list_f64("nonlinear", resolved(1)),
        list_f64("interaction", resolved(2)),
        list_f64("nonlinear_interaction", resolved(3)),
        list_f64("df", col(|r| r.df)),
        list_f64("lr_chi_square", col(|r| r.lr_chisq)),
        list_f64("aic", col(|r| r.aic)),
        list_f64("bic", col(|r| r.bic)),
        list_f64("aic_c", col(|r| r.aic_c)),
        Series::new(
            "best".into(),
            [if rows.is_empty() {
                None
            } else {
                Some(best as u32)
            }],
        ),
        list_f64("best_coefficients", best_coef),
        Series::new("n_observations".into(), [n as u32]),
    ];
    StructChunked::from_series("pentrace".into(), 1, fields.iter()).map(|ca| ca.into_series())
}

/// rms `pentrace`. inputs[0] = y, inputs[1..] = design.
#[cfg(feature = "python")]
#[polars_expr(output_type_func=pentrace_output_dtype)]
fn pl_pentrace(inputs: &[Series], kwargs: PentraceKwargs) -> PolarsResult<Series> {
    pentrace_fit(inputs, &kwargs)
}
