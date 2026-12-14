//! PyO3 wrapper for multinomial logistic regression (`MultinomialLogistic`, as
//! scikit-learn's `LogisticRegression`).

use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::solvers::{FittedMultinomialLogistic, IterativeFit};

use crate::expressions::multinomial_builder;
use crate::pymodels::py_ordinal::{
    arr, check_cols, check_rows, col_vec, decode_outcome, encode_like, level_labels, opt_weights,
};
use crate::utils::{IntoNumpy, ToFaer};

// ============================================================================
// MultinomialLogistic
// ============================================================================

/// Multinomial (softmax) logistic regression with an elastic-net penalty, as
/// scikit-learn's ``LogisticRegression``.
///
/// Minimises ``sum_i w_i loss_i + (1/C) * (l1_ratio * ||B||_1 +
/// (1 - l1_ratio)/2 * ||B||_2^2)`` with unpenalized intercepts. With two
/// classes ``coefficients`` has one row (the log-odds of the second class);
/// with ``K >= 3`` classes one row per class (softmax), centred to sum to zero
/// across classes.
///
/// Parameters
/// ----------
/// C : float, default 1.0
///     Inverse penalty strength (``float("inf")``: unpenalized maximum
///     likelihood, as ``nnet::multinom``).
/// l1_ratio : float, default 0.0
///     Elastic-net mixing in [0, 1] (0 ridge, 1 lasso).
/// with_intercept : bool, default True
///     Fit unpenalized intercepts.
/// max_iter : int, default 100
///     Maximum proximal Newton iterations.
/// tol : float, default 1e-8
///     Convergence tolerance.
///
/// Notes
/// -----
/// No standard errors: upstream fits the penalized (sklearn) objective and
/// reports none. String labels are handled as in ``Ordinal`` (sorted unless
/// ``levels=`` is given). Unpenalized fits are validated against
/// ``nnet::multinom`` (probabilities and log-likelihood).
///
/// Examples
/// --------
/// >>> from polars_statistics import MultinomialLogistic
/// >>> model = MultinomialLogistic(C=10.0).fit(x, y)
/// >>> model.predict_proba(x[:3])
#[pyclass(name = "MultinomialLogistic")]
pub struct PyMultinomialLogistic {
    lam: f64,
    l1_ratio: f64,
    with_intercept: bool,
    max_iter: usize,
    tol: f64,
    labels: Option<Vec<String>>,
    n_observations: usize,
    fitted: Option<FittedMultinomialLogistic>,
}

impl PyMultinomialLogistic {
    fn fit_ref(&self) -> PyResult<&FittedMultinomialLogistic> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("MultinomialLogistic"))
    }

    fn x_new(&self, x: PyReadonlyArray2<'_, f64>) -> PyResult<Mat<f64>> {
        let xm = x.to_faer();
        check_cols(&xm, self.fit_ref()?.coefficients().ncols())?;
        Ok(xm)
    }
}

#[pymethods]
impl PyMultinomialLogistic {
    #[new]
    #[pyo3(signature = (C=1.0, l1_ratio=0.0, with_intercept=true, max_iter=100, tol=1e-8))]
    #[allow(non_snake_case)]
    fn new(
        C: f64,
        l1_ratio: f64,
        with_intercept: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Self> {
        if C.is_nan() || C <= 0.0 {
            return Err(PyValueError::new_err(format!("C must be > 0, got {C}")));
        }
        let lam = 1.0 / C;
        multinomial_builder(lam, l1_ratio, with_intercept, max_iter, tol)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            lam,
            l1_ratio,
            with_intercept,
            max_iter,
            tol,
            labels: None,
            n_observations: 0,
            fitted: None,
        })
    }

    /// Fit the model.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    /// y : array-like of shape (n_samples,)
    ///     Class labels (numeric or strings; at least two classes).
    /// weights : array-like, optional
    ///     Non-negative sample weights.
    /// levels : list of str, optional
    ///     Order of string labels; default sorted.
    ///
    /// Returns
    /// -------
    /// MultinomialLogistic
    #[pyo3(signature = (x, y, weights=None, levels=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: &Bound<'py, PyAny>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        levels: Option<Vec<String>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let yd = decode_outcome(y, levels)?;
        let xm = x.to_faer();
        check_rows("MultinomialLogistic", &xm, yd.values.len())?;
        let n = xm.nrows();
        let mut b = multinomial_builder(
            slf.lam,
            slf.l1_ratio,
            slf.with_intercept,
            slf.max_iter,
            slf.tol,
        )
        .map_err(PyValueError::new_err)?;
        if let Some(w) = opt_weights(weights, n, "weights")? {
            b = b.weights(Col::from_fn(n, |i| w[i]));
        }
        let fit = b
            .build()
            .fit(&xm, &Col::from_fn(n, |i| yd.values[i]))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        slf.fitted = Some(fit);
        slf.labels = yd.labels;
        slf.n_observations = n;
        Ok(slf)
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// The sorted distinct class values (codes for string labels; sklearn
    /// ``classes_``).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, self.fit_ref()?.classes()))
    }

    /// The label of each class.
    #[getter]
    fn labels(&self) -> PyResult<Vec<String>> {
        Ok(level_labels(self.fit_ref()?.classes(), &self.labels))
    }

    /// Coefficients, one row per linear predictor (sklearn ``coef_``).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.fit_ref()?.coefficients().into_numpy(py))
    }

    /// Intercepts, one per linear predictor (sklearn ``intercept_``).
    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.intercepts())))
    }

    /// Weighted log-likelihood at the fit.
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.log_likelihood())
    }

    /// The minimised objective (negative log-likelihood plus the penalty).
    #[getter]
    fn objective(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.objective())
    }

    /// Number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        self.fit_ref()?;
        Ok(self.n_observations)
    }

    /// Proximal Newton iterations used.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.iterations())
    }

    /// Whether the fit converged.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fit_ref()?.converged())
    }

    /// Linear predictors ``x @ coefficients.T + intercepts``.
    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.decision_function(&xm)).into_numpy(py))
    }

    /// Class probabilities ``(n, K)``, columns in ``classes`` order.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.predict_proba(&xm)).into_numpy(py))
    }

    /// The most probable class of each row (a value of ``classes``).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = self.x_new(x)?;
        Ok(arr(py, &col_vec(&self.fit_ref()?.predict(&xm))))
    }

    /// Classification accuracy on ``(x, y)`` (labels encoded as in ``fit``).
    fn score(&self, x: PyReadonlyArray2<'_, f64>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
        let xm = self.x_new(x)?;
        let v = encode_like(y, &self.labels)?;
        if v.len() != xm.nrows() {
            return Err(PyValueError::new_err(format!(
                "y has {} entries but x has {} rows",
                v.len(),
                xm.nrows()
            )));
        }
        Ok(self.fit_ref()?.score(&xm, &Col::from_fn(v.len(), |i| v[i])))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }

    /// Readable multi-line summary of the results.
    fn summary(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::generic_summary(slf.as_any())
    }
}
