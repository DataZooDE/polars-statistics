//! Shared helpers for the anofox-regression 0.12 inference / diagnostics
//! surface on the PyModels (phase 22): prediction standard errors, HC and
//! cluster-robust covariance, partial-residual / added-variable data and
//! PRESS statistics.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::diagnostics::{
    added_variable, partial_residuals, press, Augmentable, PartialResiduals,
};
use anofox_regression::inference::{
    ClusterOptions, ClusterType, HcType, PredictSeOptions, PredictWithSe, PredictionSe,
};
use anofox_regression::solvers::FittedRegressor;
use anofox_regression::{IntervalType, PredictionType};
use faer::{Col, Mat};

use crate::utils::{IntoNumpy, ToFaer};

/// Parse an HC variant name (case-insensitive): `hc0`, `hc1`, `hc2`, `hc3`.
pub(crate) fn parse_hc(hc_type: &str) -> PyResult<HcType> {
    match hc_type.to_ascii_lowercase().as_str() {
        "hc0" => Ok(HcType::HC0),
        "hc1" => Ok(HcType::HC1),
        "hc2" => Ok(HcType::HC2),
        "hc3" => Ok(HcType::HC3),
        other => Err(PyValueError::new_err(format!(
            "unknown hc_type '{other}' (expected 'hc0', 'hc1', 'hc2' or 'hc3')"
        ))),
    }
}

/// Parse a linear-solver name (case-insensitive): `qr`, `svd`, `cholesky`;
/// `None` keeps the estimator's default.
pub(crate) fn parse_solve_method(
    s: Option<&str>,
) -> PyResult<Option<anofox_regression::SolverType>> {
    use anofox_regression::SolverType;
    match s.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("qr") => Ok(Some(SolverType::Qr)),
        Some("svd") => Ok(Some(SolverType::Svd)),
        Some("cholesky") => Ok(Some(SolverType::Cholesky)),
        Some(other) => Err(PyValueError::new_err(format!(
            "unknown solve_method '{other}' (expected 'qr', 'svd' or 'cholesky')"
        ))),
    }
}

/// Parse a lambda-scaling name: `raw` (default) or `glmnet`.
pub(crate) fn parse_lambda_scaling(s: &str) -> PyResult<anofox_regression::LambdaScaling> {
    use anofox_regression::LambdaScaling;
    match s.to_ascii_lowercase().as_str() {
        "raw" => Ok(LambdaScaling::Raw),
        "glmnet" => Ok(LambdaScaling::Glmnet),
        other => Err(PyValueError::new_err(format!(
            "unknown lambda_scaling '{other}' (expected 'raw' or 'glmnet')"
        ))),
    }
}

/// Build [`PredictSeOptions`] from the Python keyword arguments.
pub(crate) fn predict_se_options(
    level: f64,
    interval: &str,
    scale: &str,
) -> PyResult<PredictSeOptions> {
    if !(level > 0.0 && level < 1.0) {
        return Err(PyValueError::new_err(format!(
            "level must be in (0, 1), got {level}"
        )));
    }
    let mut o = PredictSeOptions::new().level(level);
    o = match interval.to_ascii_lowercase().as_str() {
        "confidence" => o.confidence(),
        "prediction" => o.prediction(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown interval '{other}' (expected 'confidence' or 'prediction')"
            )))
        }
    };
    o = match scale.to_ascii_lowercase().as_str() {
        "response" => o.response(),
        "link" => o.link(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown scale '{other}' (expected 'response' or 'link')"
            )))
        }
    };
    Ok(o)
}

/// `predict_se` result as a dict: `fit`, `se_fit`, `lower`, `upper` (arrays),
/// `df` (t degrees of freedom; `inf` for GLMs), `residual_scale` (σ for
/// linear models, `None` for GLMs), `level`, `interval`, `scale`.
pub(crate) fn predict_se_dict<'py, F: PredictWithSe + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    x: PyReadonlyArray2<'py, f64>,
    level: f64,
    interval: &str,
    scale: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = predict_se_options(level, interval, scale)?;
    let x_mat = x.to_faer();
    let r = fitted
        .predict_se(&x_mat, &options)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    prediction_se_to_dict(py, &r)
}

/// Convert a [`PredictionSe`] to the `predict_se` dict (see [`predict_se_dict`]).
pub(crate) fn prediction_se_to_dict<'py>(
    py: Python<'py>,
    r: &PredictionSe,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("fit", (&r.fit).into_numpy(py))?;
    dict.set_item("se_fit", (&r.se_fit).into_numpy(py))?;
    dict.set_item("lower", (&r.lower).into_numpy(py))?;
    dict.set_item("upper", (&r.upper).into_numpy(py))?;
    dict.set_item("df", r.df)?;
    dict.set_item("residual_scale", r.residual_scale)?;
    dict.set_item("level", r.level)?;
    dict.set_item(
        "interval",
        match r.interval {
            IntervalType::Prediction => "prediction",
            _ => "confidence",
        },
    )?;
    dict.set_item(
        "scale",
        match r.scale {
            PredictionType::Link => "link",
            _ => "response",
        },
    )?;
    Ok(dict)
}

/// Parse the cluster labels (1-D: one clustering dimension; 2-D `(n, d)`:
/// `d` dimensions, e.g. two-way clustering) into dense 0-based codes per
/// dimension. Arbitrary integer labels are re-coded.
pub(crate) fn cluster_codes(clusters: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    fn recode(labels: &[i64]) -> Vec<usize> {
        let mut map = std::collections::BTreeMap::new();
        labels
            .iter()
            .map(|l| {
                let next = map.len();
                *map.entry(*l).or_insert(next)
            })
            .collect()
    }
    if let Ok(a) = clusters.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(vec![recode(&a.as_array().to_vec())]);
    }
    if let Ok(a) = clusters.extract::<PyReadonlyArray1<'_, i32>>() {
        let v: Vec<i64> = a.as_array().iter().map(|&l| i64::from(l)).collect();
        return Ok(vec![recode(&v)]);
    }
    if let Ok(a) = clusters.extract::<PyReadonlyArray2<'_, i64>>() {
        let view = a.as_array();
        return Ok((0..view.ncols())
            .map(|j| recode(&view.column(j).to_vec()))
            .collect());
    }
    if let Ok(a) = clusters.extract::<PyReadonlyArray2<'_, i32>>() {
        let view = a.as_array();
        return Ok((0..view.ncols())
            .map(|j| {
                let v: Vec<i64> = view.column(j).iter().map(|&l| i64::from(l)).collect();
                recode(&v)
            })
            .collect());
    }
    Err(PyValueError::new_err(
        "clusters must be a 1-D (one dimension) or 2-D (n, d) integer (int32 / int64) array",
    ))
}

/// Build [`ClusterOptions`] from `type` (`HC0`..`HC3`) and `cadjust`.
pub(crate) fn cluster_options(cluster_type: &str, cadjust: bool) -> PyResult<ClusterOptions> {
    let kind = match cluster_type.to_ascii_lowercase().as_str() {
        "hc0" => ClusterType::HC0,
        "hc1" => ClusterType::HC1,
        "hc2" => ClusterType::HC2,
        "hc3" => ClusterType::HC3,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown cluster type '{other}' (expected 'hc0', 'hc1', 'hc2' or 'hc3')"
            )))
        }
    };
    Ok(ClusterOptions::cr1().kind(kind).cadjust(cadjust))
}

/// Check the cluster vectors have one entry per row of `x`.
pub(crate) fn check_cluster_rows(codes: &[Vec<usize>], n: usize) -> PyResult<()> {
    if let Some(c) = codes.iter().find(|c| c.len() != n) {
        return Err(PyValueError::new_err(format!(
            "clusters has {} rows but x has {n} — they must match",
            c.len()
        )));
    }
    Ok(())
}

/// `partial_residuals` result as a dict: `terms` (0-based feature columns,
/// aliased columns skipped), `component` and `partial_residual` (2-D,
/// `(n_samples, n_terms)`).
pub(crate) fn partial_residuals_dict<'py, F: FittedRegressor + ?Sized>(
    py: Python<'py>,
    fitted: &F,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x_mat = x.to_faer();
    let y_col = y.to_faer();
    let parts = partial_residuals(fitted, &x_mat, &y_col)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    partial_residuals_to_dict(py, &parts, x_mat.nrows())
}

/// Convert per-term [`PartialResiduals`] (`n` rows) to the
/// `partial_residuals` dict (see [`partial_residuals_dict`]).
pub(crate) fn partial_residuals_to_dict<'py>(
    py: Python<'py>,
    parts: &[PartialResiduals],
    n: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let k = parts.len();
    let component = Mat::from_fn(n, k, |i, j| parts[j].component[i]);
    let partial = Mat::from_fn(n, k, |i, j| parts[j].partial_residual[i]);
    let dict = PyDict::new(py);
    let terms: Vec<usize> = parts.iter().map(|p| p.term).collect();
    dict.set_item("terms", PyArray1::from_vec(py, terms))?;
    dict.set_item("component", (&component).into_numpy(py))?;
    dict.set_item("partial_residual", (&partial).into_numpy(py))?;
    Ok(dict)
}

/// `added_variable` result as a dict: `terms`, `x_residual` and
/// `y_residual` (2-D, `(n_samples, n_features)`), `slope` (per column).
pub(crate) fn added_variable_dict<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    weights: Option<&Col<f64>>,
    with_intercept: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let n_x = x.shape()[0];
    let n_y = y.shape()[0];
    if n_x != n_y {
        return Err(PyValueError::new_err(format!(
            "added_variable: x has {n_x} rows but y has {n_y} — they must match."
        )));
    }
    let x_mat = x.to_faer();
    let y_col = y.to_faer();
    let av = added_variable(&x_mat, &y_col, weights, with_intercept)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n = x_mat.nrows();
    let k = av.len();
    let xr = Mat::from_fn(n, k, |i, j| av[j].x_residual[i]);
    let yr = Mat::from_fn(n, k, |i, j| av[j].y_residual[i]);
    let dict = PyDict::new(py);
    let terms: Vec<usize> = av.iter().map(|a| a.term).collect();
    let slopes: Vec<f64> = av.iter().map(|a| a.slope).collect();
    dict.set_item("terms", PyArray1::from_vec(py, terms))?;
    dict.set_item("x_residual", (&xr).into_numpy(py))?;
    dict.set_item("y_residual", (&yr).into_numpy(py))?;
    dict.set_item("slope", PyArray1::from_vec(py, slopes))?;
    Ok(dict)
}

/// `press` result as a dict: `press`, `press_rmse`, `loo_r_squared`, `n`.
pub(crate) fn press_dict<'py, M: Augmentable + ?Sized>(
    py: Python<'py>,
    fitted: &M,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    weights: Option<&Col<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let n_x = x.shape()[0];
    let n_y = y.shape()[0];
    if n_x != n_y {
        return Err(PyValueError::new_err(format!(
            "press: x has {n_x} rows but y has {n_y} — they must match."
        )));
    }
    let x_mat = x.to_faer();
    let y_col = y.to_faer();
    let p =
        press(fitted, &x_mat, &y_col, weights).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    dict.set_item("press", p.press)?;
    dict.set_item("press_rmse", p.press_rmse)?;
    dict.set_item("loo_r_squared", p.loo_r_squared)?;
    dict.set_item("n", p.n)?;
    Ok(dict)
}

/// Validate optional prior weights (length `n`, finite, non-negative) and
/// convert them to a faer column.
pub(crate) fn prior_weights(
    model: &str,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    n: usize,
) -> PyResult<Option<Col<f64>>> {
    let Some(w) = weights else {
        return Ok(None);
    };
    let w_col = w.to_faer();
    if w_col.nrows() != n {
        return Err(PyValueError::new_err(format!(
            "{model}.fit: weights has {} entries but y has {n} — they must match.",
            w_col.nrows()
        )));
    }
    if w_col.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(PyValueError::new_err(format!(
            "{model}.fit: weights must be finite and non-negative."
        )));
    }
    Ok(Some(w_col))
}

/// A row-major `Vec<Vec<f64>>` matrix as a 2-D numpy array.
pub(crate) fn rows_to_numpy<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> Bound<'py, PyArray2<f64>> {
    let n = rows.len();
    let k = rows.first().map_or(0, |r| r.len());
    let m = Mat::from_fn(n, k, |i, j| rows[i][j]);
    (&m).into_numpy(py)
}
