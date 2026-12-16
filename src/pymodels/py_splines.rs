//! Python functions over fitted regression splines (`rcs_restate`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::splines::{Rcs, RcsNorm};

/// Restate a fitted restricted cubic spline in unrestricted truncated-power
/// form, as ``Hmisc::rcspline.restate``:
/// ``f(x) = intercept + linear*x + sum_j cubic[j] * (x - knots[j])_+^3``.
///
/// Parameters
/// ----------
/// knots : list of float
///     The spline's knots (as :func:`rcs_knots` reports them).
/// coefficients : list of float
///     The ``len(knots) - 1`` coefficients of the ``rcs`` basis columns.
/// intercept : float, default 0.0
///     The model intercept.
/// norm : int, default 2
///     The basis normalisation used in the fit (see :func:`rcs`).
///
/// Returns
/// -------
/// dict
///     ``intercept``, ``linear``, ``knots`` and ``cubic`` (one coefficient
///     per knot).
#[pyfunction]
#[pyo3(name = "_rcs_restate", signature = (knots, coefficients, intercept=0.0, norm=2))]
pub(crate) fn rcs_restate_fn<'py>(
    py: Python<'py>,
    knots: Vec<f64>,
    coefficients: Vec<f64>,
    intercept: f64,
    norm: u8,
) -> PyResult<Bound<'py, PyDict>> {
    let norm = match norm {
        0 => RcsNorm::None,
        1 => RcsNorm::LastInterval,
        2 => RcsNorm::Range,
        other => {
            return Err(PyValueError::new_err(format!(
                "norm must be 0, 1 or 2, got {other}"
            )))
        }
    };
    let rcs = Rcs::new(&knots)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .with_norm(norm);
    let r = rcs
        .restate(intercept, &coefficients)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("intercept", r.intercept)?;
    d.set_item("linear", r.linear)?;
    d.set_item("knots", r.knots)?;
    d.set_item("cubic", r.cubic)?;
    Ok(d)
}
