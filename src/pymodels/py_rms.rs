//! Python functions for rms-style term inference on any fit's coefficients
//! (`wald_anova_from_fit`, `fastbw_from_fit`).

use faer::{Col, Mat};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::inference::WaldDistribution;

use crate::expressions::{
    build_model_spec, fastbw_rule, fastbw_steps, linear_predictors as linear_predictors_of,
    nomogram_table, wald_anova_rows, EffectsSpecKwargs, NomogramOptions, RmsTermKwargs,
};

fn to_col(v: &[f64]) -> Col<f64> {
    Col::from_fn(v.len(), |i| v[i])
}

fn to_mat(rows: &[Vec<f64>], what: &str) -> PyResult<Mat<f64>> {
    let m = rows.len();
    if rows.iter().any(|r| r.len() != m) {
        return Err(PyValueError::new_err(format!(
            "{what}: vcov must be square"
        )));
    }
    Ok(Mat::from_fn(m, m, |i, j| rows[i][j]))
}

fn term_kwargs(
    term_names: Vec<String>,
    term_columns: Vec<Vec<usize>>,
    term_nonlinear: Vec<Vec<bool>>,
    term_interaction: Vec<Option<Vec<usize>>>,
    term_restricted: Vec<bool>,
) -> RmsTermKwargs {
    RmsTermKwargs {
        term_names,
        term_columns,
        term_nonlinear,
        term_interaction,
        term_restricted,
    }
}

/// rms `anova` Wald chunk tests from slope coefficients (no intercept) and
/// their covariance, in the design order of the term structure.
#[pyfunction]
#[pyo3(
    name = "_wald_anova",
    signature = (beta, vcov, term_names, term_columns, term_nonlinear, term_interaction,
                 term_restricted, df_residual=None, sigma2=None)
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wald_anova_fn<'py>(
    py: Python<'py>,
    beta: Vec<f64>,
    vcov: Vec<Vec<f64>>,
    term_names: Vec<String>,
    term_columns: Vec<Vec<usize>>,
    term_nonlinear: Vec<Vec<bool>>,
    term_interaction: Vec<Option<Vec<usize>>>,
    term_restricted: Vec<bool>,
    df_residual: Option<f64>,
    sigma2: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let what = "wald_anova_from_fit";
    let spec = term_kwargs(
        term_names,
        term_columns,
        term_nonlinear,
        term_interaction,
        term_restricted,
    );
    let dist = match df_residual {
        Some(d) if d > 0.0 => WaldDistribution::F { df_residual: d },
        Some(d) => {
            return Err(PyValueError::new_err(format!(
                "{what}: df_residual must be positive, got {d}"
            )))
        }
        None => WaldDistribution::ChiSquare,
    };
    if let Some(s) = sigma2 {
        if !(s.is_finite() && s > 0.0) {
            return Err(PyValueError::new_err(format!(
                "{what}: sigma2 must be positive, got {s}"
            )));
        }
    }
    let res = wald_anova_rows(&to_col(&beta), &to_mat(&vcov, what)?, &spec, dist, sigma2)
        .map_err(|e| PyValueError::new_err(format!("{what}: {e}")))?;
    let (rows, error) = (res.rows, res.error);
    let d = PyDict::new(py);
    d.set_item(
        "label",
        rows.iter().map(|r| r.label.clone()).collect::<Vec<_>>(),
    )?;
    d.set_item("kind", rows.iter().map(|r| r.kind).collect::<Vec<_>>())?;
    d.set_item(
        "term",
        rows.iter().map(|r| r.term.clone()).collect::<Vec<_>>(),
    )?;
    d.set_item("df", rows.iter().map(|r| r.df).collect::<Vec<_>>())?;
    d.set_item(
        "chi_square",
        rows.iter().map(|r| r.chi_square).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "f_statistic",
        rows.iter().map(|r| r.f_statistic).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "p_value",
        rows.iter().map(|r| r.p_value).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "partial_ss",
        rows.iter().map(|r| r.partial_ss).collect::<Vec<_>>(),
    )?;
    d.set_item("error", error)?;
    Ok(d)
}

/// rms `fastbw` from a fit's coefficients (`n_intercepts` intercepts first,
/// then the slopes in design order) and their covariance.
#[pyfunction]
#[pyo3(
    name = "_fastbw",
    signature = (beta, vcov, n_intercepts, term_names, term_columns, term_nonlinear,
                 term_interaction, term_restricted, rule="aic", step_type="residual",
                 sls=0.05, aics=0.0, k_aic=2.0)
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fastbw_fn<'py>(
    py: Python<'py>,
    beta: Vec<f64>,
    vcov: Vec<Vec<f64>>,
    n_intercepts: usize,
    term_names: Vec<String>,
    term_columns: Vec<Vec<usize>>,
    term_nonlinear: Vec<Vec<bool>>,
    term_interaction: Vec<Option<Vec<usize>>>,
    term_restricted: Vec<bool>,
    rule: &str,
    step_type: &str,
    sls: f64,
    aics: f64,
    k_aic: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let what = "fastbw_from_fit";
    let spec = term_kwargs(
        term_names,
        term_columns,
        term_nonlinear,
        term_interaction,
        term_restricted,
    );
    let (rule, kind) = fastbw_rule(rule, step_type, sls, aics, k_aic)
        .map_err(|e| PyValueError::new_err(format!("{what}: {e}")))?;
    let r = fastbw_steps(
        &to_col(&beta),
        &to_mat(&vcov, what)?,
        n_intercepts,
        &spec,
        rule,
        kind,
    )
    .map_err(|e| PyValueError::new_err(format!("{what}: {e}")))?;
    let d = PyDict::new(py);
    d.set_item(
        "deleted",
        r.deleted.iter().map(|x| x.term.clone()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "chi_square",
        r.deleted.iter().map(|x| x.chi_square).collect::<Vec<_>>(),
    )?;
    d.set_item("df", r.deleted.iter().map(|x| x.df).collect::<Vec<_>>())?;
    d.set_item(
        "p_value",
        r.deleted.iter().map(|x| x.p_value).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "residual_chi_square",
        r.deleted
            .iter()
            .map(|x| x.residual_chi_square)
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "residual_df",
        r.deleted.iter().map(|x| x.residual_df).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "residual_p_value",
        r.deleted
            .iter()
            .map(|x| x.residual_p_value)
            .collect::<Vec<_>>(),
    )?;
    d.set_item("aic", r.deleted.iter().map(|x| x.aic).collect::<Vec<_>>())?;
    d.set_item("kept", r.kept)?;
    d.set_item("coefficients", r.coefficients)?;
    let m = r.vcov.nrows();
    let vcov_rows: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..m).map(|j| r.vcov[(i, j)]).collect())
        .collect();
    d.set_item("vcov", vcov_rows)?;
    Ok(d)
}

/// One field of a specification dict.
fn field<'py, T: for<'a> FromPyObject<'a, 'py, Error = PyErr>>(
    d: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<T> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("spec is missing '{key}'")))?
        .extract()
}

/// The effects specification from the dict the Python wrappers build.
fn effects_spec(d: &Bound<'_, PyDict>) -> PyResult<EffectsSpecKwargs> {
    Ok(EffectsSpecKwargs {
        predictor_names: field(d, "predictor_names")?,
        predictor_kinds: field(d, "predictor_kinds")?,
        predictor_knots: field(d, "predictor_knots")?,
        predictor_n_knots: field(d, "predictor_n_knots")?,
        predictor_norm: field(d, "predictor_norm")?,
        predictor_fractied: field(d, "predictor_fractied")?,
        predictor_n_levels: field(d, "predictor_n_levels")?,
        predictor_level_labels: field(d, "predictor_level_labels")?,
        interactions: field(d, "interactions")?,
        interaction_restricted: field(d, "interaction_restricted")?,
        model: field(d, "model")?,
        level: field(d, "level")?,
    })
}

/// rms `nomogram` from a fit's coefficients (intercept first, then the
/// slopes in the design order of the specification: main effects in
/// predictor order) and the complete-case predictor columns the fit used.
#[pyfunction]
#[pyo3(
    name = "_rms_nomogram",
    signature = (beta, columns, spec, linear_predictors=None, values=None, maxscale=100.0,
                 nint=10, fun=None)
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_nomogram_fn<'py>(
    py: Python<'py>,
    beta: Vec<f64>,
    columns: Vec<Vec<f64>>,
    spec: &Bound<'py, PyDict>,
    linear_predictors: Option<Vec<f64>>,
    values: Option<Vec<Option<Vec<f64>>>>,
    maxscale: f64,
    nint: usize,
    fun: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let what = "rms_nomogram_from_fit";
    let spec = effects_spec(spec)?;
    let err = |e: String| PyValueError::new_err(format!("{what}: {e}"));
    let ms = build_model_spec(&columns, &spec, what)
        .map_err(|e| err(e.to_string()))?
        .ok_or_else(|| err("no complete rows".into()))?;
    let b = to_col(&beta);
    let lp = match linear_predictors {
        Some(lp) => lp,
        None => {
            let slices: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let design = ms.design(&slices).map_err(|e| err(format!("{e:?}")))?;
            let x = design.matrix();
            if x.ncols() + 1 != b.nrows() {
                return Err(err(format!(
                    "beta has {} entries, the design needs {} (intercept first)",
                    b.nrows(),
                    x.ncols() + 1
                )));
            }
            linear_predictors_of(&x, &b)
        }
    };
    let opts = NomogramOptions {
        values: values.unwrap_or_default(),
        maxscale,
        nint,
        fun,
    };
    let t = nomogram_table(&ms, &spec, &b, &lp, &opts).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("axis", t.axis)?;
    d.set_item("value", t.value)?;
    d.set_item("level", t.level)?;
    d.set_item("xbeta", t.xbeta)?;
    d.set_item("points", t.points)?;
    d.set_item("scale", t.scale)?;
    d.set_item("intercept", t.intercept)?;
    d.set_item("total_points", t.total_points)?;
    d.set_item("lp_at", t.lp_at)?;
    d.set_item("lp_points", t.lp_points)?;
    d.set_item("fun_at", t.fun_at)?;
    d.set_item("fun_points", t.fun_points)?;
    Ok(d)
}
