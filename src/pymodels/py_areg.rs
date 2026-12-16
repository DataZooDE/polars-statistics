//! PyO3 wrapper for additive regression with optimal transformations of
//! both sides (`Areg`, R's `Hmisc::areg`).

use faer::Mat;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::transform::{areg, Areg, AregOptions};

use crate::expressions::{areg_basis_knots, areg_options};

/// Additive regression with optimal transformations of both sides, as R's
/// ``Hmisc::areg`` (RMS §16.1).
///
/// Each predictor and the response are expanded into a restricted cubic
/// spline basis (or kept linear, or dummy-coded); the first canonical
/// correlation between the two bases gives the transformation of ``y`` and
/// the additive transformations of the predictors that maximise R². With a
/// linear ``y`` the fit is ordinary least squares on the predictor bases.
///
/// Parameters
/// ----------
/// nk : int, default 4
///     Number of spline knots; 0 makes every spline linear.
/// x_types : list of {"s", "l", "c"}, optional
///     Per predictor: restricted cubic spline (``"s"``, default), linear
///     (``"l"``) or categorical (``"c"``, dummies for every value but the
///     smallest).
/// y_type : {"s", "l", "c"}, default "s"
///     Type of the response.
///
/// Examples
/// --------
/// >>> from polars_statistics import Areg
/// >>> fit = Areg(nk=4, x_types=["s", "s", "c"]).fit(X, y)
/// >>> fit.r_squared, fit.inverse_y(fit.linear_predictors)
#[pyclass(name = "Areg")]
pub struct PyAreg {
    options: AregOptions,
    fitted: Option<Areg>,
}

impl PyAreg {
    fn fit_ref(&self) -> PyResult<&Areg> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Areg"))
    }
}

fn col_to_numpy<'py>(py: Python<'py>, c: &faer::Col<f64>) -> Bound<'py, PyArray1<f64>> {
    c.iter().copied().collect::<Vec<f64>>().into_pyarray(py)
}

fn matrix(x: &PyReadonlyArray2<'_, f64>) -> Mat<f64> {
    let a = x.as_array();
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]])
}

/// SplitMix64 for seeded bootstrap resamples.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[pymethods]
impl PyAreg {
    #[new]
    #[pyo3(signature = (nk=4, x_types=None, y_type="s"))]
    fn new(nk: usize, x_types: Option<Vec<String>>, y_type: &str) -> PyResult<Self> {
        let options =
            areg_options(nk, x_types.as_deref(), y_type).map_err(PyValueError::new_err)?;
        Ok(Self {
            options,
            fitted: None,
        })
    }

    /// Fit the transformations.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n, p)
    ///     Predictors (categorical predictors as numeric codes).
    /// y : array-like of shape (n,)
    ///     Response.
    ///
    /// Returns
    /// -------
    /// Areg
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let xm = matrix(&x);
        let yv = y.as_slice()?.to_vec();
        if xm.nrows() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "x has {} rows but y has {} values",
                xm.nrows(),
                yv.len()
            )));
        }
        let fit = areg(&xm, &yv, &slf.options).map_err(|e| PyValueError::new_err(e.to_string()))?;
        slf.fitted = Some(fit);
        Ok(slf)
    }

    /// Intercept followed by the coefficients of the predictor bases
    /// (``xcoefficients``).
    #[getter]
    fn x_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(col_to_numpy(py, &self.fit_ref()?.x_coefficients))
    }

    /// Intercept followed by the coefficients of the response basis
    /// (``ycoefficients``).
    #[getter]
    fn y_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(col_to_numpy(py, &self.fit_ref()?.y_coefficients))
    }

    /// R² of the transformed response on the transformed predictors.
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.r_squared)
    }

    /// Mean ``|y - ŷ|`` (``ŷ`` the back-transformed linear predictor);
    /// None when the response transformation is not monotone.
    #[getter]
    fn mad(&self) -> PyResult<Option<f64>> {
        Ok(self.fit_ref()?.mad)
    }

    /// Median ``|y - ŷ|``.
    #[getter]
    fn med(&self) -> PyResult<Option<f64>> {
        Ok(self.fit_ref()?.med)
    }

    /// Basis columns of each predictor (``xdf``).
    #[getter]
    fn x_df(&self) -> PyResult<Vec<usize>> {
        Ok(self.fit_ref()?.x_df.clone())
    }

    /// Basis columns of the response (``ydf``).
    #[getter]
    fn y_df(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.y_df)
    }

    /// Transformed response (``ty``).
    #[getter]
    fn transformed_y<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(col_to_numpy(py, &self.fit_ref()?.transformed_y))
    }

    /// Transformed (centered) predictors (``tx``), shape (n, p).
    #[getter]
    fn transformed_x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let tx = &self.fit_ref()?.transformed_x;
        let rows: Vec<Vec<f64>> = (0..tx.nrows())
            .map(|i| (0..tx.ncols()).map(|j| tx[(i, j)]).collect())
            .collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Linear predictors on the transformed-``y`` scale.
    #[getter]
    fn linear_predictors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(col_to_numpy(py, &self.fit_ref()?.linear_predictors))
    }

    /// ``transformed_y - linear_predictors``.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(col_to_numpy(py, &self.fit_ref()?.residuals))
    }

    /// Knots of the response spline (``yparms``); empty unless ``y_type="s"``.
    #[getter]
    fn y_knots(&self) -> PyResult<Vec<f64>> {
        Ok(self.fit_ref()?.y_knots().unwrap_or(&[]).to_vec())
    }

    /// Per predictor: its basis kind and knots / levels, as a list of dicts
    /// ``{"type": "s"|"l"|"c", "knots": [...]}``.
    fn x_bases<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        use anofox_regression::transform::AregBasis;
        self.fit_ref()?
            .x_bases()
            .iter()
            .map(|b| {
                let d = PyDict::new(py);
                let kind = match b {
                    AregBasis::Spline { .. } => "s",
                    AregBasis::Categorical { .. } => "c",
                    _ => "l",
                };
                d.set_item("type", kind)?;
                d.set_item("knots", areg_basis_knots(b))?;
                Ok(d)
            })
            .collect()
    }

    /// The fitted transformation of ``y`` at new values.
    fn transform_y<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.fit_ref()?.transform_y(y.as_slice()?);
        Ok(v.into_pyarray(py))
    }

    /// Linear predictors (transformed-``y`` scale) for new rows of ``x``.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fit = self.fit_ref()?;
        let xm = matrix(&x);
        if xm.ncols() != fit.x_df.len() {
            return Err(PyValueError::new_err(format!(
                "x has {} columns, the model has {} predictors",
                xm.ncols(),
                fit.x_df.len()
            )));
        }
        Ok(fit.predict(&xm).into_pyarray(py))
    }

    /// Back-transform values of the transformed response to the ``y``
    /// scale (``yinv``): linear interpolation of the transformation on 1000
    /// points over the range of ``y``, constant beyond it. Raises when the
    /// transformation is not monotone over the range of ``y``.
    fn inverse_y<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.fit_ref()?
            .inverse_y(t.as_slice()?)
            .map(|v| v.into_pyarray(py))
            .ok_or_else(|| {
                PyValueError::new_err("the response transformation is not monotone (no inverse)")
            })
    }

    /// Bootstrap optimism of R², mean and median ``|error|``, as
    /// ``areg(B = )``.
    ///
    /// Parameters
    /// ----------
    /// indices : list of array-like of int, optional
    ///     The resamples (0-based row indices of the fitted data), e.g.
    ///     R's own ``sample`` draws. Default: ``n_boot`` seeded resamples.
    /// n_boot : int, default 100
    /// seed : int, default 42
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``r2_optimism``, ``r2_corrected``, ``mad_optimism``,
    ///     ``mad_corrected``, ``med_optimism``, ``med_corrected``.
    #[pyo3(signature = (indices=None, n_boot=100, seed=42))]
    fn bootstrap<'py>(
        &self,
        py: Python<'py>,
        indices: Option<Vec<Vec<usize>>>,
        n_boot: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fit = self.fit_ref()?;
        let n = fit.linear_predictors.nrows();
        let idx = match indices {
            Some(v) => {
                if v.iter().flatten().any(|&i| i >= n) {
                    return Err(PyValueError::new_err(format!(
                        "bootstrap indices must be < {n} (the fitted rows)"
                    )));
                }
                v
            }
            None => {
                let mut state = seed;
                (0..n_boot)
                    .map(|_| {
                        (0..n)
                            .map(|_| (splitmix(&mut state) % n as u64) as usize)
                            .collect()
                    })
                    .collect()
            }
        };
        let b = fit
            .bootstrap(&idx)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("r2_optimism", b.r2_optimism)?;
        d.set_item("r2_corrected", b.r2_corrected)?;
        d.set_item("mad_optimism", b.mad_optimism)?;
        d.set_item("mad_corrected", b.mad_corrected)?;
        d.set_item("med_optimism", b.med_optimism)?;
        d.set_item("med_corrected", b.med_corrected)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        match &self.fitted {
            Some(f) => format!("Areg(fitted, r_squared={:.4})", f.r_squared),
            None => "Areg(not fitted)".to_string(),
        }
    }
}
