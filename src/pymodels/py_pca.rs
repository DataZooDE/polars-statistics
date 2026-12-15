//! PyO3 wrapper for principal component analysis
//! (`anofox_statistics::multivariate::Pca`).

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::multivariate::{pca_with_options, Pca, PcaOptions};

use crate::pymodels::monitoring_common::{
    check_fitted_dict, np1, np2, pca_from_dict, rows_f64, value_err,
};

/// Principal component analysis (R ``prcomp``, scikit-learn ``PCA``).
///
/// Centres the columns (and with ``scale=True`` divides them by their sample standard
/// deviations, R ``prcomp(scale. = TRUE)``), then takes the eigen-decomposition of the
/// covariance (or of the Gram matrix when there are more columns than rows). Each
/// loading vector is signed so its largest-magnitude entry is positive. Validated
/// against R ``prcomp``.
///
/// The fitted state (``center``, ``scale``, ``sdev``, ``rotation``,
/// ``explained_variance_ratio``) is plain arrays: ``to_dict()`` / ``from_dict()``
/// persist it, and ``ps.pca_transform(cols, model=pca)`` applies it inside Polars.
///
/// Parameters
/// ----------
/// scale : bool, default False
///     Scale the columns to unit variance before the decomposition.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import PCA
/// >>> X = np.random.default_rng(0).normal(size=(50, 4))
/// >>> pca = PCA(scale=True).fit(X)
/// >>> pca.explained_variance_ratio
/// >>> pca.transform(X, n_components=2).shape
#[pyclass(name = "PCA")]
pub struct PyPCA {
    scaled: bool,
    fitted: Option<Pca>,
}

impl PyPCA {
    fn model(&self) -> PyResult<&Pca> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("PCA"))
    }

    fn k(&self, n_components: Option<usize>) -> PyResult<usize> {
        let p = self.model()?;
        let k = n_components.unwrap_or(p.n_components());
        if k == 0 || k > p.n_components() {
            return Err(value_err(format!(
                "n_components must be in 1..={}, got {}",
                p.n_components(),
                k
            )));
        }
        Ok(k)
    }
}

#[pymethods]
impl PyPCA {
    /// Create an unfitted PCA.
    #[new]
    #[pyo3(signature = (scale=false))]
    fn new(scale: bool) -> Self {
        Self {
            scaled: scale,
            fitted: None,
        }
    }

    /// Fit the PCA.
    ///
    /// Parameters
    /// ----------
    /// X : array-like of shape (n_samples, n_features)
    ///     Finite data, at least two rows.
    ///
    /// Returns
    /// -------
    /// self
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let rows = rows_f64("X", x)?;
        let opts = PcaOptions { scale: slf.scaled };
        slf.fitted = Some(pca_with_options(&rows, &opts).map_err(value_err)?);
        Ok(slf)
    }

    /// Principal component scores of ``X`` (``(n_samples, n_components)``).
    ///
    /// ``n_components=None`` uses every component.
    #[pyo3(signature = (x, n_components=None))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        n_components: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.k(n_components)?;
        let rows = rows_f64("X", x)?;
        np2(py, &self.model()?.transform(&rows, k).map_err(value_err)?)
    }

    /// Rows of ``X`` rebuilt from their first ``n_components`` components, on the
    /// original scale.
    #[pyo3(signature = (x, n_components=None))]
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        n_components: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.k(n_components)?;
        let rows = rows_f64("X", x)?;
        np2(py, &self.model()?.reconstruct(&rows, k).map_err(value_err)?)
    }

    /// Per-row reconstruction error: the Euclidean distance between the standardised
    /// row and its reconstruction from ``n_components`` components.
    #[pyo3(signature = (x, n_components=None))]
    fn reconstruction_error<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        n_components: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let k = self.k(n_components)?;
        let rows = rows_f64("X", x)?;
        Ok(np1(
            py,
            &self
                .model()?
                .reconstruction_error(&rows, k)
                .map_err(value_err)?,
        ))
    }

    /// Smallest number of components whose cumulative explained variance exceeds
    /// ``share`` (scikit-learn's ``n_components=share`` rule, ``0 < share < 1``).
    fn n_components_for_variance(&self, share: f64) -> PyResult<usize> {
        self.model()?
            .n_components_for_variance(share)
            .map_err(value_err)
    }

    /// Whether the PCA has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Column means of the training data.
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.center))
    }

    /// Column standard deviations used for scaling (``None`` when ``scale=False``).
    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        Ok(self.model()?.scale.as_ref().map(|s| np1(py, s)))
    }

    /// Standard deviations of the components (R ``prcomp$sdev``).
    #[getter]
    fn sdev<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.sdev))
    }

    /// Loadings, ``(n_features, n_components)`` (R ``prcomp$rotation``).
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        np2(py, &self.model()?.rotation)
    }

    /// Share of the total variance per component.
    #[getter]
    fn explained_variance_ratio<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.explained_variance_ratio))
    }

    /// Number of components (``min(n_samples - 1, n_features)``).
    #[getter]
    fn n_components(&self) -> PyResult<usize> {
        Ok(self.model()?.n_components())
    }

    /// Number of features.
    #[getter]
    fn n_features(&self) -> PyResult<usize> {
        Ok(self.model()?.center.len())
    }

    /// Rebuild a fitted PCA from ``to_dict()`` output (keys ``center``, ``scale``,
    /// ``sdev``, ``rotation``, ``explained_variance_ratio``).
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        check_fitted_dict("PCA", d)?;
        let p = pca_from_dict("PCA", d)?;
        Ok(Self {
            scaled: p.scale.is_some(),
            fitted: Some(p),
        })
    }

    /// Importance of the components, as R ``summary(prcomp(...))``.
    fn summary(&self) -> PyResult<String> {
        let p = self.model()?;
        let mut out = String::from("PCA\n===\n");
        out.push_str(&format!(
            "{} features, {} components, scaled: {}\n\n",
            p.center.len(),
            p.n_components(),
            p.scale.is_some()
        ));
        out.push_str(&format!(
            "{:<6} {:>12} {:>12} {:>12}\n",
            "", "sdev", "proportion", "cumulative"
        ));
        let mut cum = 0.0;
        for (j, (s, r)) in p.sdev.iter().zip(&p.explained_variance_ratio).enumerate() {
            cum += r;
            out.push_str(&format!(
                "{:<6} {:>12.6} {:>12.6} {:>12.6}\n",
                format!("PC{}", j + 1),
                s,
                r,
                cum
            ));
        }
        Ok(out)
    }

    /// Concise representation.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the fitted state as a plain Python ``dict`` (``{"fitted": False}`` if
    /// unfitted); ``from_dict`` rebuilds the PCA from it.
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
