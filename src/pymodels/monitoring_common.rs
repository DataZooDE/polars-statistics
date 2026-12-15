//! Shared input / persistence helpers for the monitoring classes (`IsotonicCalibrator`,
//! `PlattCalibrator`, `PCA`, `ReconstructionDrift`, `CBPE`).
//!
//! Inputs are read through `numpy.asarray(obj, dtype=float64)`, so lists, numpy arrays
//! of any numeric or boolean dtype, Polars Series and DataFrames are all accepted.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::multivariate::Pca;

fn as_float_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = obj.py().import("numpy")?;
    np.call_method1("asarray", (obj, "float64"))
}

/// A 1-d float vector.
pub fn vec_f64(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let arr = as_float_array(obj)?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be one-dimensional, got {ndim} dimensions"
        )));
    }
    let arr: PyReadonlyArray1<f64> = arr.extract()?;
    Ok(arr.as_array().to_vec())
}

/// A 1-d boolean vector (labels or predictions: bool, or numbers where non-zero is
/// true).
pub fn vec_bool(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let v = vec_f64(name, obj)?;
    if v.iter().any(|x| x.is_nan()) {
        return Err(PyValueError::new_err(format!(
            "{name} must not contain missing values"
        )));
    }
    Ok(v.into_iter().map(|x| x != 0.0).collect())
}

/// A 2-d float matrix as rows (`(n_samples, n_features)`).
pub fn rows_f64(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let arr = as_float_array(obj)?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must be two-dimensional (n_samples, n_features), got {ndim} dimensions"
        )));
    }
    let arr: PyReadonlyArray2<f64> = arr.extract()?;
    let a = arr.as_array();
    Ok(a.rows().into_iter().map(|r| r.to_vec()).collect())
}

/// Vector to a numpy array.
pub fn np1<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, v.to_vec())
}

/// Rows to a 2-d numpy array (`(0, 0)` for no rows).
pub fn np2<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if rows.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 0], false));
    }
    PyArray2::from_vec2(py, rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Upstream error to `ValueError`.
pub fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A required item of a `from_dict` mapping.
pub fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(format!("missing key '{key}'")))
}

/// An optional item (absent or `None` gives `None`).
pub fn opt_item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(d.get_item(key)?.filter(|v| !v.is_none()))
}

/// Error for a `from_dict` of an unfitted model's `to_dict()`.
pub fn check_fitted_dict(cls: &str, d: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(f) = d.get_item("fitted")? {
        if !f.extract::<bool>().unwrap_or(true) {
            return Err(PyValueError::new_err(format!(
                "{cls}.from_dict: the dict describes an unfitted model"
            )));
        }
    }
    Ok(())
}

/// Rebuild a [`Pca`] from the `center`, `scale`, `sdev`, `rotation` and
/// `explained_variance_ratio` items, checking the shapes.
pub fn pca_from_dict(cls: &str, d: &Bound<'_, PyDict>) -> PyResult<Pca> {
    let center = vec_f64("center", &item(d, "center")?)?;
    let scale = match opt_item(d, "scale")? {
        Some(s) => Some(vec_f64("scale", &s)?),
        None => None,
    };
    let sdev = vec_f64("sdev", &item(d, "sdev")?)?;
    let rotation = rows_f64("rotation", &item(d, "rotation")?)?;
    let explained_variance_ratio = vec_f64(
        "explained_variance_ratio",
        &item(d, "explained_variance_ratio")?,
    )?;
    let (dd, k) = (center.len(), sdev.len());
    let ok = dd > 0
        && k > 0
        && rotation.len() == dd
        && rotation.iter().all(|r| r.len() == k)
        && explained_variance_ratio.len() == k
        && scale.as_ref().is_none_or(|s| s.len() == dd);
    if !ok {
        return Err(PyValueError::new_err(format!(
            "{cls}.from_dict: inconsistent shapes (center {dd}, sdev {k}, rotation {} rows)",
            rotation.len()
        )));
    }
    Ok(Pca {
        center,
        scale,
        sdev,
        rotation,
        explained_variance_ratio,
    })
}

/// A threshold method and its value limits from Python arguments (`method` is
/// `"std"`, `"constant"` or `"relative"`).
pub fn threshold_method(
    method: &str,
    lower: Option<f64>,
    upper: Option<f64>,
) -> PyResult<anofox_statistics::monitoring::ThresholdMethod> {
    use anofox_statistics::monitoring::ThresholdMethod;
    match method {
        "std" => Ok(ThresholdMethod::StandardDeviation { lower, upper }),
        "constant" => Ok(ThresholdMethod::Constant { lower, upper }),
        "relative" => Ok(ThresholdMethod::Relative { lower, upper }),
        other => Err(PyValueError::new_err(format!(
            "method must be 'std', 'constant' or 'relative', got '{other}'"
        ))),
    }
}

/// A threshold band as `{"lower": ..., "upper": ...}`.
pub fn band_dict<'py>(
    py: Python<'py>,
    band: &anofox_statistics::monitoring::ThresholdBand,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("lower", band.lower)?;
    d.set_item("upper", band.upper)?;
    Ok(d)
}
