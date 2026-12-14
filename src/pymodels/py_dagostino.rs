//! PyO3 wrapper for D'Agostino-Pearson test.

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use anofox_statistics::dagostino_k_squared;

use super::py_ttest_ind::TestResult;

/// D'Agostino-Pearson K-squared test for normality.
///
/// Tests the null hypothesis that the data was drawn from a normal
/// distribution. This test is based on the skewness and kurtosis
/// of the sample.
///
/// After ``fit``: ``statistic`` (K-squared), ``p_value`` (chi-square, 2 df) and the
/// component z-scores ``z_skewness`` (D'Agostino 1970, R ``moments::agostino.test``)
/// and ``z_kurtosis`` (Anscombe & Glynn 1983, R ``moments::anscombe.test``), with
/// ``statistic = z_skewness**2 + z_kurtosis**2``.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import DAgostino
/// >>>
/// >>> x = np.random.randn(50)
/// >>>
/// >>> test = DAgostino()
/// >>> test.fit(x)
/// >>> print(test.statistic, test.p_value, test.z_skewness, test.z_kurtosis)
#[pyclass(name = "DAgostino")]
pub struct PyDAgostino {
    fitted: Option<TestResult>,
    /// Component z-scores (z_skewness, z_kurtosis) of the fitted test.
    z_scores: Option<(f64, f64)>,
}

#[pymethods]
impl PyDAgostino {
    /// Create a new D'Agostino-Pearson test.
    #[new]
    fn new() -> Self {
        Self {
            fitted: None,
            z_scores: None,
        }
    }

    /// Perform the D'Agostino-Pearson test on a sample.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples,)
    ///     Sample data (should have at least 20 observations).
    ///
    /// Returns
    /// -------
    /// self
    ///     Fitted test with results.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let x_vec: Vec<f64> = x.as_slice()?.to_vec();

        if x_vec.len() < 20 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Sample must have at least 20 observations",
            ));
        }

        let result = dagostino_k_squared(&x_vec)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        slf.fitted = Some(TestResult {
            statistic: result.statistic,
            p_value: result.p_value,
            n1: x_vec.len(),
            n2: None,
        });
        slf.z_scores = Some((result.z_skewness, result.z_kurtosis));

        Ok(slf)
    }

    /// Check if the test has been performed.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Get the test statistic (K-squared).
    #[getter]
    fn statistic(&self) -> PyResult<f64> {
        self.fitted
            .as_ref()
            .map(|r| r.statistic)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("DAgostino"))
    }

    /// Get the p-value.
    #[getter]
    fn p_value(&self) -> PyResult<f64> {
        self.fitted
            .as_ref()
            .map(|r| r.p_value)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("DAgostino"))
    }

    /// Skewness z-score (D'Agostino 1970; R ``moments::agostino.test``).
    #[getter]
    fn z_skewness(&self) -> PyResult<f64> {
        self.z_scores
            .map(|z| z.0)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("DAgostino"))
    }

    /// Kurtosis z-score (Anscombe & Glynn 1983; R ``moments::anscombe.test``).
    #[getter]
    fn z_kurtosis(&self) -> PyResult<f64> {
        self.z_scores
            .map(|z| z.1)
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("DAgostino"))
    }

    /// Get a formatted summary of the test results.
    fn summary(&self) -> PyResult<String> {
        let result = self
            .fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("DAgostino"))?;

        let significance = if result.p_value < 0.05 {
            "Reject H0 (data is NOT normally distributed) at alpha=0.05"
        } else {
            "Fail to reject H0 (data may be normally distributed) at alpha=0.05"
        };

        Ok(format!(
            "D'Agostino-Pearson Normality Test\n\
             =================================\n\n\
             K-squared:       {:>12.4}\n\
             P-value:         {:>12.4e}\n\
             Sample size:     n={}\n\n\
             H0: Data is normally distributed\n\
             Result: {}",
            result.statistic, result.p_value, result.n1, significance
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
