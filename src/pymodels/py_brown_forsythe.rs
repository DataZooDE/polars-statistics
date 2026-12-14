//! PyO3 wrapper for Brown-Forsythe test.

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use anofox_statistics::brown_forsythe;

use super::py_ttest_ind::TestResult;

/// Brown-Forsythe test for equality of variances.
///
/// Tests the null hypothesis that all input samples are from populations
/// with equal variances. It is more robust to departures from normality
/// than Levene's test.
///
/// After ``fit``: ``statistic`` (F), ``p_value``, and the F degrees of freedom
/// ``df1`` (k - 1) and ``df2`` (N - k), as R ``car::leveneTest(center = median)``.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import BrownForsythe
/// >>>
/// >>> x = np.random.randn(50)
/// >>> y = np.random.randn(50) * 2  # Different variance
/// >>>
/// >>> test = BrownForsythe()
/// >>> test.fit(x, y)
/// >>> print(test.statistic, test.p_value, test.df1, test.df2)
#[pyclass(name = "BrownForsythe")]
pub struct PyBrownForsythe {
    fitted: Option<TestResult>,
    /// F degrees of freedom (df1, df2) of the fitted test.
    dfs: Option<(f64, f64)>,
}

#[pymethods]
impl PyBrownForsythe {
    /// Create a new Brown-Forsythe test.
    #[new]
    fn new() -> Self {
        Self {
            fitted: None,
            dfs: None,
        }
    }

    /// Perform the Brown-Forsythe test on two samples.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples,)
    ///     First sample.
    /// y : array-like of shape (n_samples,)
    ///     Second sample.
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted test with results.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let x_vec: Vec<f64> = x.as_slice()?.to_vec();
        let y_vec: Vec<f64> = y.as_slice()?.to_vec();

        let groups: [&[f64]; 2] = [&x_vec, &y_vec];
        let result = brown_forsythe(&groups)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(TestResult {
            statistic: result.statistic,
            p_value: result.p_value,
            n1: x_vec.len(),
            n2: Some(y_vec.len()),
        });
        slf.dfs = Some((result.df1, result.df2));

        Ok(slf)
    }

    /// Check if the test has been performed.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get the test statistic.
    #[getter]
    fn statistic(&self) -> PyResult<f64> {
        self.fitted
            .as_ref()
            .map(|r| r.statistic)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("BrownForsythe"))
    }

    /// Get the p-value.
    #[getter]
    fn p_value(&self) -> PyResult<f64> {
        self.fitted
            .as_ref()
            .map(|r| r.p_value)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("BrownForsythe"))
    }

    /// Numerator degrees of freedom of the F statistic (k - 1).
    #[getter]
    fn df1(&self) -> PyResult<f64> {
        self.dfs
            .map(|d| d.0)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("BrownForsythe"))
    }

    /// Denominator degrees of freedom of the F statistic (N - k).
    #[getter]
    fn df2(&self) -> PyResult<f64> {
        self.dfs
            .map(|d| d.1)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("BrownForsythe"))
    }

    /// Get a formatted summary of the test results.
    fn summary(&self) -> PyResult<String> {
        let result = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("BrownForsythe"))?;

        let significance = if result.p_value < 0.05 {
            "Reject H0 (variances are unequal) at alpha=0.05"
        } else {
            "Fail to reject H0 (variances may be equal) at alpha=0.05"
        };

        Ok(format!(
            "Brown-Forsythe Test\n\
             ===================\n\n\
             Test statistic:  {:>12.4}\n\
             P-value:         {:>12.4e}\n\
             Sample sizes:    n1={}, n2={}\n\n\
             H0: All groups have equal variances\n\
             Result: {}",
            result.statistic,
            result.p_value,
            result.n1,
            result.n2.unwrap_or(0),
            significance
        ))
    }
    /// Informative repr: class name plus key state; never panics if unfitted.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the results as a plain Python ``dict`` (``{"fitted": False}`` if unfitted).
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
