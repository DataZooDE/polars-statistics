//! PyO3 wrapper for the continuation-ratio ordinal model (`ContinuationRatio`,
//! as `rms::cr.setup` + `lrm`).

use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::solvers::{
    cr_setup, ContinuationRatioRegressor, FittedContinuationRatio, IterativeFit,
};

use crate::expressions::continuation_ratio_term_names;
use crate::pymodels::py_ordinal::{
    arr, check_cols, check_level, check_rows, col_vec, decode_outcome, level_labels, normal_crit,
    normal_p, opt_weights,
};
use crate::utils::{IntoNumpy, ToFaer};

// ============================================================================
// ContinuationRatio
// ============================================================================

/// Continuation-ratio ordinal model (RMS §13.4), as ``lrm`` on
/// ``rms::cr.setup`` data.
///
/// ``logit P(Y = y_j | Y >= y_j, x) = theta_j + x @ gamma`` (plus a
/// cohort-specific slope for the columns in ``cohort_specific``),
/// ``j = 1..k-1``. The coefficients are, in order (``terms``): the intercept
/// ``theta_1``, the cohort effects ``theta_j - theta_1`` (``cohort=y>=…``;
/// the first cohort, rms's ``"all"``, is the reference), the slopes
/// ``x1..xp``, then the cohort-specific slope differences ``x<j>:cohort=…``.
///
/// Parameters
/// ----------
/// cohort_specific : list of int, optional
///     0-based predictor columns whose slope may differ by cohort.
/// confidence_level : float, default 0.95
///     Level of the coefficient intervals.
///
/// Notes
/// -----
/// The outcome needs at least three levels; string labels are handled as in
/// ``Ordinal``. Validated against ``rms::cr.setup`` + ``lrm`` / ``glm`` on the
/// ``anofox-regression`` 0.12.2 reference fixtures.
///
/// Examples
/// --------
/// >>> from polars_statistics import ContinuationRatio
/// >>> model = ContinuationRatio().fit(x, y)
/// >>> model.terms, model.coefficients
/// >>> model.predict_proba(x[:3])
#[pyclass(name = "ContinuationRatio")]
pub struct PyContinuationRatio {
    cohort_specific: Vec<usize>,
    confidence_level: f64,
    labels: Option<Vec<String>>,
    n_observations: usize,
    fitted: Option<FittedContinuationRatio>,
}

impl PyContinuationRatio {
    fn fit_ref(&self) -> PyResult<&FittedContinuationRatio> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("ContinuationRatio"))
    }

    fn x_new(&self, x: PyReadonlyArray2<'_, f64>) -> PyResult<Mat<f64>> {
        let xm = x.to_faer();
        check_cols(&xm, self.fit_ref()?.n_features())?;
        Ok(xm)
    }

    fn se(&self) -> PyResult<Vec<f64>> {
        let v = self.fit_ref()?.vcov();
        Ok((0..v.nrows()).map(|j| v[(j, j)].sqrt()).collect())
    }

    fn limits(&self, sign: f64) -> PyResult<Vec<f64>> {
        let z = normal_crit(self.confidence_level);
        let coef = self.fit_ref()?.coefficients();
        Ok(self
            .se()?
            .iter()
            .enumerate()
            .map(|(j, s)| coef[j] + sign * z * s)
            .collect())
    }
}

#[pymethods]
impl PyContinuationRatio {
    #[new]
    #[pyo3(signature = (cohort_specific=None, confidence_level=0.95))]
    fn new(cohort_specific: Option<Vec<usize>>, confidence_level: f64) -> PyResult<Self> {
        check_level("confidence_level", confidence_level)?;
        Ok(Self {
            cohort_specific: cohort_specific.unwrap_or_default(),
            confidence_level,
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
    ///     Predictors (no intercept column).
    /// y : array-like of shape (n_samples,)
    ///     Ordered outcome with at least three levels (numeric or labels).
    /// weights : array-like, optional
    ///     Case weights (each subject's weight applies to all its expanded
    ///     records).
    /// levels : list of str, optional
    ///     Order of string labels (lowest first); default sorted.
    ///
    /// Returns
    /// -------
    /// ContinuationRatio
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
        check_rows("ContinuationRatio", &xm, yd.values.len())?;
        let n = xm.nrows();
        let w = opt_weights(weights, n, "weights")?;
        let mut b = ContinuationRatioRegressor::builder().cohort_specific(&slf.cohort_specific);
        if let Some(w) = &w {
            b = b.weights(w);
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

    /// The distinct outcome values (codes for a string outcome).
    #[getter]
    fn levels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, self.fit_ref()?.levels()))
    }

    /// The label of each level.
    #[getter]
    fn labels(&self) -> PyResult<Vec<String>> {
        Ok(level_labels(self.fit_ref()?.levels(), &self.labels))
    }

    /// Coefficient names, in the order of ``coefficients``.
    #[getter]
    fn terms(&self) -> PyResult<Vec<String>> {
        let f = self.fit_ref()?;
        Ok(continuation_ratio_term_names(
            &level_labels(f.levels(), &self.labels),
            f.n_features(),
            f.cohort_specific(),
        ))
    }

    /// Intercept, cohort effects, slopes and cohort-specific slope
    /// differences (see ``terms``).
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.coefficients())))
    }

    /// Standard errors of ``coefficients``.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.se()?))
    }

    /// Wald z statistics.
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let c = self.fit_ref()?.coefficients();
        let v: Vec<f64> = self
            .se()?
            .iter()
            .enumerate()
            .map(|(j, s)| c[j] / s)
            .collect();
        Ok(arr(py, &v))
    }

    /// Two-sided p-values of the Wald z statistics.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let c = self.fit_ref()?.coefficients();
        let v: Vec<f64> = self
            .se()?
            .iter()
            .enumerate()
            .map(|(j, s)| normal_p(c[j] / s))
            .collect();
        Ok(arr(py, &v))
    }

    /// Lower Wald confidence limits.
    #[getter]
    fn conf_interval_lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.limits(-1.0)?))
    }

    /// Upper Wald confidence limits.
    #[getter]
    fn conf_interval_upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.limits(1.0)?))
    }

    /// Covariance of ``coefficients``.
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok((&self.fit_ref()?.vcov()).into_numpy(py))
    }

    /// Maximised log-likelihood.
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.log_likelihood())
    }

    /// AIC ``-2 loglik + 2 * n_coefficients``.
    #[getter]
    fn aic(&self) -> PyResult<f64> {
        let f = self.fit_ref()?;
        let k = f.coefficients().iter().filter(|c| c.is_finite()).count() as f64;
        Ok(-2.0 * f.log_likelihood() + 2.0 * k)
    }

    /// Number of observations (subjects, before expansion).
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        self.fit_ref()?;
        Ok(self.n_observations)
    }

    /// IRLS iterations of the logistic fit on the expanded data.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.iterations())
    }

    /// Whether the logistic fit converged.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fit_ref()?.converged())
    }

    /// Conditional probabilities ``P(Y = y_j | Y >= y_j, x)``, shape
    /// ``(n, k - 1)``.
    fn predict_conditional<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.conditional_probabilities(&xm)).into_numpy(py))
    }

    /// Category probabilities ``P(Y = y_j | x)``, shape ``(n, k)``.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.category_probabilities(&xm)).into_numpy(py))
    }

    /// The most probable level of each row (a value of ``levels``).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = self.x_new(x)?;
        let f = self.fit_ref()?;
        let p = f.category_probabilities(&xm);
        let v: Vec<f64> = (0..p.nrows())
            .map(|i| {
                let best = (0..p.ncols()).fold(0, |b, j| if p[(i, j)] > p[(i, b)] { j } else { b });
                f.levels()[best]
            })
            .collect();
        Ok(arr(py, &v))
    }

    /// The expanded data of ``rms::cr.setup(y)``.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``y`` (binary response per record), ``cohort`` (0 = ``"all"``),
    ///     ``subs`` (original row), ``reps`` (records per row) and ``levels``.
    #[staticmethod]
    fn cr_setup<'py>(
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let yc: Col<f64> = y.to_faer();
        let s = cr_setup(&yc).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("y", arr(py, &col_vec(&s.y)))?;
        d.set_item("cohort", PyArray1::from_slice(py, &s.cohort))?;
        d.set_item("subs", PyArray1::from_slice(py, &s.subs))?;
        d.set_item("reps", PyArray1::from_slice(py, &s.reps))?;
        d.set_item("levels", arr(py, &s.levels))?;
        Ok(d)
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
