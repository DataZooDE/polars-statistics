//! PyO3 wrapper for Bounded Least Squares regression.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::{BlsRegressor, FittedRegressor, Regressor};
use anofox_regression::{HasModelInfo, ModelInfo};

use crate::utils::{IntoNumpy, ToFaer};

/// Bounded Least Squares regression model.
///
/// Fits a linear model with box constraints on the coefficients.
/// Can be used for non-negative least squares (NNLS) by setting lower_bound=0.
///
/// Parameters
/// ----------
/// lower_bound : float, optional
///     Lower bound for all coefficients. Use None for no lower bound.
/// upper_bound : float, optional
///     Upper bound for all coefficients. Use None for no upper bound.
/// with_intercept : bool, default True
///     Whether to include an intercept term in the model.
/// max_iter : int, default 1000
///     Maximum number of iterations for the active set algorithm.
/// tol : float, default 1e-6
///     Convergence tolerance.
/// lower_bounds : sequence of float, optional
///     Per-coefficient lower bounds (one per feature; ``-inf`` for
///     unbounded). Overrides ``lower_bound`` (anofox-regression
///     ``BlsRegressorBuilder::lower_bounds``; R ``bvls(bl=)``).
/// upper_bounds : sequence of float, optional
///     Per-coefficient upper bounds (one per feature; ``inf`` for
///     unbounded). Overrides ``upper_bound`` (R ``bvls(bu=)``).
#[pyclass(name = "BLS")]
pub struct PyBLS {
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    lower_bounds: Option<Vec<f64>>,
    upper_bounds: Option<Vec<f64>>,
    fitted: Option<Box<dyn FittedRegressor + Send + Sync>>,
    /// Captured from the concrete fit at `fit` time — `HasModelInfo` is not a
    /// supertrait of `FittedRegressor`, so it cannot be read back from the
    /// boxed `fitted` field once type-erased. Reports `"nnls"` or `"bls"`
    /// depending on the bounds (upstream `BlsRegressor::model_info`).
    model_info: Option<ModelInfo>,
}

#[pymethods]
impl PyBLS {
    #[new]
    #[pyo3(signature = (lower_bound=None, upper_bound=None, add_intercept=None, with_intercept=None, max_iter=1000, tol=1e-6, lower_bounds=None, upper_bounds=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lower_bound: Option<f64>,
        upper_bound: Option<f64>,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iter: usize,
        tol: f64,
        lower_bounds: Option<Vec<f64>>,
        upper_bounds: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        if let (Some(lo), Some(up)) = (&lower_bounds, &upper_bounds) {
            if lo.len() != up.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "lower_bounds has {} entries but upper_bounds has {}",
                    lo.len(),
                    up.len()
                )));
            }
        }
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            lower_bound,
            upper_bound,
            with_intercept,
            max_iter,
            tol,
            lower_bounds,
            upper_bounds,
            fitted: None,
            model_info: None,
        })
    }

    /// Create a Non-Negative Least Squares model (coefficients >= 0).
    #[staticmethod]
    #[pyo3(signature = (with_intercept=true, max_iter=1000, tol=1e-6))]
    fn nnls(with_intercept: bool, max_iter: usize, tol: f64) -> Self {
        Self {
            lower_bound: Some(0.0),
            upper_bound: None,
            with_intercept,
            max_iter,
            tol,
            lower_bounds: None,
            upper_bounds: None,
            fitted: None,
            model_info: None,
        }
    }

    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("BLS", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();

        let mut builder = BlsRegressor::builder()
            .with_intercept(slf.with_intercept)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol);

        if let Some(lb) = slf.lower_bound {
            builder = builder.lower_bound_all(lb);
        }
        if let Some(ub) = slf.upper_bound {
            builder = builder.upper_bound_all(ub);
        }
        for (name, bounds) in [
            ("lower_bounds", &slf.lower_bounds),
            ("upper_bounds", &slf.upper_bounds),
        ] {
            if let Some(b) = bounds {
                if b.len() != x_mat.ncols() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "{name} has {} entries but X has {} columns",
                        b.len(),
                        x_mat.ncols()
                    )));
                }
            }
        }
        if let Some(lo) = &slf.lower_bounds {
            builder = builder.lower_bounds(lo.clone());
        }
        if let Some(up) = &slf.upper_bounds {
            builder = builder.upper_bounds(up.clone());
        }

        let model = builder.build();

        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.model_info = Some(fitted.model_info());
        slf.fitted = Some(Box::new(fitted));
        Ok(slf)
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;

        let x_mat = x.to_faer();
        let predictions = fitted.predict(&x_mat);

        Ok(predictions.into_numpy(py))
    }

    /// R² (coefficient of determination) of the prediction on ``(X, y)``.
    ///
    /// Defined as ``1 - SS_res / SS_tot``; ``1.0`` is a perfect fit. Consistent
    /// with :meth:`sklearn.base.RegressorMixin.score`.
    fn score<'py>(
        &self,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;

        Ok(fitted.coefficients().into_numpy(py))
    }

    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;

        Ok(fitted.intercept())
    }

    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;

        Ok(fitted.r_squared())
    }

    /// Model type (`"nnls"` when every bound is `[0, inf)`, else `"bls"`),
    /// error family and link of the fit (anofox-regression ModelInfo).
    #[getter]
    fn model_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let info = self
            .model_info
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("BLS"))?;
        crate::pymodels::model_info::model_info_dict(py, info)
    }

    /// Informative repr: class name plus key state; never panics if unfitted.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }

    /// Readable multi-line summary of the results.
    fn summary(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::generic_summary(slf.as_any())
    }
}
