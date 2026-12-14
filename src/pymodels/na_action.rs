//! Shared `na_action` handling for the PyModels (R's `na.action`).
//!
//! anofox-regression applies a [`NaAction`] before every fit of OLS, WLS,
//! Ridge, ElasticNet and the classic GLMs. Its default is `Omit` (R's
//! `na.omit`), which is what a PyModel fit with NaN rows did before the
//! `na_action` keyword existed, so `na_action=None` keeps that behaviour.
//! `Exclude` (R's `na.exclude`) fits the same complete cases but pads the
//! per-observation accessors (residuals, fitted values) back to the input
//! length with NaN; [`pad`] does that padding.

use anofox_regression::core::{NaAction, RegressionResult};
use faer::Col;
use pyo3::prelude::*;

/// Parse the `na_action` keyword (`None` keeps the upstream default, `Omit`).
pub(crate) fn parse(model: &str, s: Option<&str>) -> PyResult<Option<NaAction>> {
    let Some(s) = s else { return Ok(None) };
    match s.to_ascii_lowercase().as_str() {
        "omit" => Ok(Some(NaAction::Omit)),
        "exclude" => Ok(Some(NaAction::Exclude)),
        "fail" => Ok(Some(NaAction::Fail)),
        "pass" => Ok(Some(NaAction::Pass)),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{model}: unknown na_action '{other}' (expected 'omit', 'exclude', 'fail' or 'pass')"
        ))),
    }
}

/// Name of the effective NA action (`None` means the upstream default `"omit"`).
pub(crate) fn name(a: Option<NaAction>) -> &'static str {
    match a.unwrap_or_default() {
        NaAction::Exclude => "exclude",
        NaAction::Fail => "fail",
        NaAction::Pass => "pass",
        _ => "omit",
    }
}

/// Pad a per-observation vector of the complete cases back to the input
/// length with NaN at the dropped rows when the fit used `Exclude`
/// (anofox-regression `NaInfo::expand`); unchanged otherwise.
pub(crate) fn pad(result: &RegressionResult, v: &Col<f64>) -> Col<f64> {
    match &result.na_info {
        Some(info) if info.needs_expansion() && v.nrows() == info.n_clean => info.expand(v),
        _ => v.clone(),
    }
}

/// Number of input rows dropped for missing values (0 without NaN or under
/// `pass` / `fail`).
pub(crate) fn n_removed(result: &RegressionResult) -> usize {
    result.n_na_removed()
}
