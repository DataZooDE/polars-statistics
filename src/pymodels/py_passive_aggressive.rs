//! PyO3 wrapper for PassiveAggressive regression (online learner).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use anofox_regression::solvers::IterativeFit;
use anofox_regression::solvers::{
    FittedPassiveAggressive, FittedRegressor, PaLoss, PaState, PassiveAggressiveRegressor,
    Regressor,
};

use crate::utils::{IntoNumpy, ToFaer};

/// Passive-Aggressive regression model (online learner).
///
/// Supports both batch fitting (``fit``) and incremental single-sample updates
/// (``partial_fit``). Particularly useful for streaming data where the full
/// design matrix cannot be materialised up front.
///
/// Parameters
/// ----------
/// c : float, default 1.0
///     Aggressiveness / regularisation parameter. Smaller values impose
///     stronger regularisation; must be > 0.
/// epsilon : float, default 0.1
///     Width of the insensitivity band. Residuals smaller than ``epsilon``
///     trigger no update.
/// with_intercept : bool, default True
///     Whether to fit an intercept term.
/// max_iter : int, default 1000
///     Maximum number of passes over the training data during ``fit``.
/// tol : float, default 1e-3
///     Convergence tolerance on weight change between passes.
/// shuffle : bool, default True
///     Whether to shuffle the training data on each pass during ``fit``.
/// loss : str, default "epsilon_insensitive"
///     Loss function: ``"epsilon_insensitive"`` or
///     ``"squared_epsilon_insensitive"``.
/// random_state : int, default 0
///     Seed for the random number generator (used when ``shuffle=True``).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import PassiveAggressive
/// >>>
/// >>> X = np.random.randn(100, 3)
/// >>> y = X @ [1.0, -1.0, 0.5] + 0.1 * np.random.randn(100)
/// >>> model = PassiveAggressive().fit(X, y)
/// >>> model.predict(X).shape
/// (100,)
/// >>> # Online single-sample update:
/// >>> model.partial_fit(X[0], y[0])
#[pyclass(name = "PassiveAggressive")]
pub struct PyPassiveAggressive {
    c: f64,
    epsilon: f64,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    shuffle: bool,
    loss: String,
    random_state: u64,
    fitted: Option<FittedPassiveAggressive>,
    state: Option<PaState>,
}

// Plain impl block — helper methods NOT exposed to Python.
impl PyPassiveAggressive {
    /// Build a PassiveAggressiveRegressor from the current field values.
    fn build_model(&self) -> PassiveAggressiveRegressor {
        let pa_loss = match self.loss.as_str() {
            "squared_epsilon_insensitive" => PaLoss::SquaredEpsilonInsensitive,
            _ => PaLoss::EpsilonInsensitive,
        };
        PassiveAggressiveRegressor::builder()
            .c(self.c)
            .epsilon(self.epsilon)
            .with_intercept(self.with_intercept)
            .max_iter(self.max_iter)
            .tolerance(self.tol)
            .shuffle(self.shuffle)
            .loss(pa_loss)
            .random_state(self.random_state)
            .build()
    }
}

#[pymethods]
impl PyPassiveAggressive {
    #[new]
    #[pyo3(signature = (c=1.0, epsilon=0.1, add_intercept=None, with_intercept=None, max_iter=1000, tol=1e-3, shuffle=true, loss="epsilon_insensitive", random_state=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        c: f64,
        epsilon: f64,
        add_intercept: Option<bool>,
        with_intercept: Option<bool>,
        max_iter: usize,
        tol: f64,
        shuffle: bool,
        loss: &str,
        random_state: u64,
    ) -> PyResult<Self> {
        let with_intercept =
            crate::pymodels::errors::resolve_intercept(py, add_intercept, with_intercept, true)?;
        Ok(Self {
            c,
            epsilon,
            with_intercept,
            max_iter,
            tol,
            shuffle,
            loss: loss.to_owned(),
            random_state,
            fitted: None,
            state: None,
        })
    }

    /// Fit the model on the full training set.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Training data.
    /// y : array-like of shape (n_samples,)
    ///     Target values.
    ///
    /// Returns
    /// -------
    /// self
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("PassiveAggressive", &x, &y)?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        let model = slf.build_model();
        let fitted = model
            .fit(&x_mat, &y_col)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        slf.fitted = Some(fitted);
        Ok(slf)
    }

    /// Perform a single online update with one sample.
    ///
    /// Lazily initialises the streaming state on the first call. The state
    /// persists across successive ``partial_fit`` calls so the model learns
    /// incrementally.
    ///
    /// Parameters
    /// ----------
    /// x_row : 1-D array of shape (n_features,)
    ///     Feature values for a single sample.
    /// y_value : float
    ///     Target value for the sample.
    fn partial_fit(&mut self, x_row: PyReadonlyArray1<'_, f64>, y_value: f64) -> PyResult<()> {
        let slice = x_row.as_slice().map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "x_row must be a contiguous (C-order) 1-D float64 array; \
                     try passing np.ascontiguousarray(x_row) if it is a slice",
            )
        })?;
        let n_features = slice.len();
        // Validate feature-count consistency before get_or_insert_with (WR-04).
        if let Some(ref state) = self.state {
            if state.weights.len() != n_features {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "x_row has {} features but model was initialized with {}",
                    n_features,
                    state.weights.len()
                )));
            }
        }
        // Build model before taking mutable borrow of state to avoid borrow conflict.
        let model = self.build_model();
        let state = self.state.get_or_insert_with(|| PaState::new(n_features));
        model
            .partial_fit(state, slice, y_value)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }

    /// Predict response values from the online state (after ``partial_fit``).
    ///
    /// Use this method when the model was trained exclusively via ``partial_fit``
    /// and ``is_fitted()`` returns ``False``.  For models trained with ``fit``
    /// prefer :meth:`predict` which uses the full fitted object.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     Feature matrix.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of shape (n_samples,)
    fn predict_from_state<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let state = self.state.as_ref().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "No partial_fit state available; call partial_fit at least once",
            )
        })?;
        let x_mat = x.to_faer();
        let n = x_mat.nrows();
        let p = x_mat.ncols();
        let intercept = if self.with_intercept {
            state.intercept
        } else {
            0.0
        };
        let preds: Vec<f64> = (0..n)
            .map(|i| {
                let mut v = intercept;
                for j in 0..p {
                    v += x_mat[(i, j)] * state.weights[j];
                }
                v
            })
            .collect();
        Ok(PyArray1::from_vec(py, preds))
    }

    /// Predict response values.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        let x_mat = x.to_faer();
        Ok(fitted.predict(&x_mat).into_numpy(py))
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        let x_mat = x.to_faer();
        let y_col = y.to_faer();
        Ok(fitted.score(&x_mat, &y_col))
    }

    /// Whether the model has been fitted (either via ``fit`` or ``partial_fit``).
    fn is_fitted(&self) -> bool {
        self.fitted.is_some() || self.state.is_some()
    }

    /// Number of training iterations performed (early-stop count).
    #[getter]
    fn n_iter(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        Ok(fitted.iterations())
    }

    /// Final model coefficients (excluding intercept).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        Ok(fitted.coefficients().into_numpy(py))
    }

    /// Intercept term (None if with_intercept=False).
    #[getter]
    fn intercept(&self) -> PyResult<Option<f64>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        Ok(fitted.intercept())
    }

    /// R-squared coefficient of determination.
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        Ok(fitted.result().r_squared)
    }

    /// Number of observations used in the batch fit.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        Ok(fitted.result().n_observations)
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
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PassiveAggressive"))?;
        crate::pymodels::model_info::model_info_dict(py, fitted.model_info())
    }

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
