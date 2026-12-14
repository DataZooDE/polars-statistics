//! PyO3 wrapper for Isotonic (Monotonic) regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{FittedIsotonic, FittedRegressor, IsotonicRegressor, OutOfBounds};

use crate::utils::{IntoNumpy, ToFaer};

/// Isotonic (Monotonic) Regression model.
///
/// Fits a non-decreasing (or non-increasing) step function to the data
/// using the Pool Adjacent Violators Algorithm (PAVA). This is useful
/// when you know the relationship between X and Y should be monotonic.
///
/// Parameters
/// ----------
/// increasing : bool, default True
///     Whether to fit an increasing (True) or decreasing (False) function.
/// out_of_bounds : str, default "clip"
///     How to handle predictions outside the training range:
///     - "clip": Clip to boundary values
///     - "nan": Return NaN for out-of-bounds
///     - "extrapolate": Use nearest boundary value (same as clip for step function)
/// tolerance : float, default 1e-10
///     Two x values closer than this are tied (pooled into one block)
///     (anofox-regression ``IsotonicRegressorBuilder::tolerance``).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import Isotonic
/// >>>
/// >>> x = np.array([1, 2, 3, 4, 5, 6])
/// >>> y = np.array([1, 2, 1.5, 4, 3.5, 6])  # Non-monotonic
/// >>>
/// >>> model = Isotonic(increasing=True)
/// >>> model.fit(x, y)
/// >>> model.fitted_values  # Will be monotonically increasing
#[pyclass(name = "Isotonic")]
pub struct PyIsotonic {
    increasing: bool,
    out_of_bounds: String,
    tolerance: f64,
    fitted: Option<FittedIsotonic>,
}

#[pymethods]
impl PyIsotonic {
    /// Create a new Isotonic regression model.
    #[new]
    #[pyo3(signature = (increasing=true, out_of_bounds="clip", tolerance=1e-10))]
    fn new(increasing: bool, out_of_bounds: &str, tolerance: f64) -> PyResult<Self> {
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "tolerance must be finite and >= 0, got {tolerance}"
            )));
        }
        Ok(Self {
            increasing,
            out_of_bounds: out_of_bounds.to_string(),
            tolerance,
            fitted: None,
        })
    }

    /// Fit the model to 1D data.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples,)
    ///     Feature values (will be sorted internally).
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    ///
    /// weights : array-like of shape (n_samples,), optional
    ///     Non-negative observation weights (weighted pool-adjacent-violators,
    ///     R ``Iso::pava(y, w)``).
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted model.
    #[pyo3(signature = (x, y, weights=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let x_col = x.to_faer();
        let y_col = y.to_faer();

        let oob = match slf.out_of_bounds.as_str() {
            "nan" => OutOfBounds::Nan,
            "extrapolate" => OutOfBounds::Extrapolate,
            _ => OutOfBounds::Clip,
        };

        let mut builder = IsotonicRegressor::builder()
            .increasing(slf.increasing)
            .out_of_bounds(oob)
            .tolerance(slf.tolerance);
        if let Some(w) =
            crate::pymodels::surface::prior_weights("Isotonic", weights, y_col.nrows())?
        {
            builder = builder.weights(w);
        }
        let model = builder.build();

        let fitted = model
            .fit_1d(&x_col, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Fit the model using 2D array (uses first column only).
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, 1)
    ///     Feature matrix (only first column is used).
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted model.
    #[pyo3(signature = (x, y, weights=None))]
    fn fit_2d<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        if x_mat.ncols() != 1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Isotonic regression requires exactly one feature. Use first column only.",
            ));
        }

        // Extract first column
        let x_col = faer::Col::from_fn(x_mat.nrows(), |i| x_mat[(i, 0)]);

        let oob = match slf.out_of_bounds.as_str() {
            "nan" => OutOfBounds::Nan,
            "extrapolate" => OutOfBounds::Extrapolate,
            _ => OutOfBounds::Clip,
        };

        let mut builder = IsotonicRegressor::builder()
            .increasing(slf.increasing)
            .out_of_bounds(oob)
            .tolerance(slf.tolerance);
        if let Some(w) =
            crate::pymodels::surface::prior_weights("Isotonic", weights, y_col.nrows())?
        {
            builder = builder.weights(w);
        }
        let model = builder.build();

        let fitted = model
            .fit_1d(&x_col, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Predict using the isotonic regression model.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples,)
    ///     Samples to predict.
    ///
    /// Returns
    /// -------
    /// array of shape (n_samples,)
    ///     Predicted values.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        let x_col = x.to_faer();
        let predictions = fitted.predict_1d(&x_col);

        Ok(predictions.into_numpy(py))
    }

    /// R² (coefficient of determination) of the prediction on ``(x, y)``.
    ///
    /// Isotonic regression is single-feature, so ``x`` is 1-D (matching
    /// :meth:`predict`). Defined as ``1 - SS_res / SS_tot`` for consistency with
    /// the other regressor classes.
    fn score<'py>(
        &self,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;
        let x_col = x.to_faer();
        let y_col = y.to_faer();
        let n = y_col.nrows();
        if n == 0 {
            return Err(crate::pymodels::errors::empty_input_err("Isotonic"));
        }
        if x_col.nrows() != n {
            return Err(crate::pymodels::errors::x_y_row_mismatch_err(
                "Isotonic",
                x_col.nrows(),
                n,
            ));
        }
        let preds = fitted.predict_1d(&x_col);
        let y_mean: f64 = y_col.iter().sum::<f64>() / n as f64;
        let tss: f64 = y_col.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
        let rss: f64 = y_col
            .iter()
            .zip(preds.iter())
            .map(|(&yi, &pi)| (yi - pi).powi(2))
            .sum();
        if tss == 0.0 {
            return Ok(if rss == 0.0 { 1.0 } else { 0.0 });
        }
        Ok(1.0 - rss / tss)
    }

    /// Predict using 2D array (uses first column only).
    fn predict_2d<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        let x_mat = x.to_faer();
        let predictions = fitted.predict(&x_mat);

        Ok(predictions.into_numpy(py))
    }

    /// Check if the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get whether the fit is increasing or decreasing.
    #[getter]
    fn is_increasing(&self) -> PyResult<bool> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.is_increasing())
    }

    /// Get the X thresholds of the step function.
    #[getter]
    fn x_thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.x_thresholds().into_numpy(py))
    }

    /// Get the Y values at each threshold.
    #[getter]
    fn y_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.y_values().into_numpy(py))
    }

    /// Get the fitted values for the training data.
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.fitted_values().into_numpy(py))
    }

    /// Get R-squared value.
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.result().r_squared)
    }

    /// Get residuals.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok((&fitted.result().residuals).into_numpy(py))
    }

    /// Get number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        Ok(fitted.result().n_observations)
    }

    /// Get a formatted summary of the regression results.
    fn summary(&self) -> PyResult<String> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;

        let result = fitted.result();
        let direction = if fitted.is_increasing() {
            "increasing"
        } else {
            "decreasing"
        };

        let mut summary = String::new();

        summary.push_str(&format!("Isotonic Regression Results ({})\n", direction));
        summary.push_str("==========================================\n\n");

        summary.push_str(&format!(
            "Observations:       {:>10}\n",
            result.n_observations
        ));
        summary.push_str(&format!("R-squared:          {:>10.6}\n", result.r_squared));
        summary.push_str(&format!(
            "Step function size: {:>10}\n",
            fitted.x_thresholds().nrows()
        ));

        Ok(summary)
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    /// Model type, error family (R naming; None for estimators without a
    /// likelihood) and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use anofox_regression::HasModelInfo;
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Isotonic"))?;
        crate::pymodels::model_info::model_info_dict(py, fitted.model_info())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
