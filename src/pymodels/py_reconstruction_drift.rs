//! PyO3 wrapper for multivariate drift by PCA reconstruction error
//! (`anofox_statistics::monitoring::{fit_reconstruction, ReconstructionModel}`).

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_statistics::monitoring::{
    fit_reconstruction, reconstruction_thresholds, ComponentSelection, ReconstructionModel,
    ReconstructionOptions,
};

use crate::pymodels::monitoring_common::{
    band_dict, check_fitted_dict, item, np1, np2, pca_from_dict, rows_f64, threshold_method,
    value_err, vec_f64,
};

/// Multivariate drift detection by PCA reconstruction error (NannyML's
/// ``DataReconstructionDriftCalculator``).
///
/// ``fit`` imputes missing reference values with the column means, standardises the
/// columns (population standard deviation, as scikit-learn's ``StandardScaler``) and
/// keeps the leading principal components. A row's error is the Euclidean distance
/// between its standardised values and their reconstruction from those components; a
/// chunk's value is the mean row error, with a sampling error ``std / sqrt(n)`` and a
/// band ``value -/+ 3 sampling_error``. Validated against NannyML 0.13.1.
///
/// The fitted state is plain arrays: ``to_dict()`` / ``from_dict()`` persist it, and
/// ``df.group_by("chunk").agg(ps.reconstruction_error(cols, model=drift))`` scores
/// every chunk against one reference inside Polars.
///
/// Parameters
/// ----------
/// n_components : float or int, optional
///     A float in (0, 1) keeps the fewest components whose cumulative explained
///     variance exceeds it; an int keeps that many. ``None`` (default) is NannyML's
///     0.65.
/// scale : bool, default True
///     Standardise the columns before the PCA.
/// impute_nan : bool, default True
///     Replace missing values by the reference means (else they are an error).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import ReconstructionDrift
/// >>> ref = np.random.default_rng(0).normal(size=(500, 5))
/// >>> drift = ReconstructionDrift().fit(ref)
/// >>> drift.chunk_error(ref[:100])
#[pyclass(name = "ReconstructionDrift")]
pub struct PyReconstructionDrift {
    selection: ComponentSelection,
    scale: bool,
    impute_nan: bool,
    fitted: Option<ReconstructionModel>,
}

impl PyReconstructionDrift {
    fn model(&self) -> PyResult<&ReconstructionModel> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_test_err("ReconstructionDrift"))
    }
}

fn parse_selection(n_components: Option<&Bound<'_, PyAny>>) -> PyResult<ComponentSelection> {
    let Some(v) = n_components.filter(|v| !v.is_none()) else {
        return Ok(ComponentSelection::VarianceShare(0.65));
    };
    let is_bool = v.is_instance_of::<pyo3::types::PyBool>();
    if !is_bool && v.is_instance_of::<pyo3::types::PyInt>() {
        let k: i64 = v.extract()?;
        if k < 1 {
            return Err(value_err(format!(
                "n_components must be a positive int or a float in (0, 1), got {k}"
            )));
        }
        return Ok(ComponentSelection::Fixed(k as usize));
    }
    let share: f64 = if is_bool {
        f64::NAN
    } else {
        v.extract().unwrap_or(f64::NAN)
    };
    if !(share > 0.0 && share < 1.0) {
        return Err(value_err(format!(
            "n_components must be a positive int or a float in (0, 1), got {}",
            v.repr()?
        )));
    }
    Ok(ComponentSelection::VarianceShare(share))
}

#[pymethods]
impl PyReconstructionDrift {
    /// Create an unfitted reconstruction drift calculator.
    #[new]
    #[pyo3(signature = (n_components=None, scale=true, impute_nan=true))]
    fn new(
        n_components: Option<&Bound<'_, PyAny>>,
        scale: bool,
        impute_nan: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            selection: parse_selection(n_components)?,
            scale,
            impute_nan,
            fitted: None,
        })
    }

    /// Fit on reference data.
    ///
    /// Parameters
    /// ----------
    /// reference : array-like of shape (n_samples, n_features)
    ///     Reference rows (NaN allowed with ``impute_nan=True``), at least two.
    ///
    /// Returns
    /// -------
    /// self
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        reference: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let rows = rows_f64("reference", reference)?;
        let opts = ReconstructionOptions {
            n_components: slf.selection,
            scale: slf.scale,
            impute_nan: slf.impute_nan,
        };
        slf.fitted = Some(fit_reconstruction(&rows, &opts).map_err(value_err)?);
        Ok(slf)
    }

    /// Reconstruction error of each row of ``X``.
    fn row_errors<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let rows = rows_f64("X", x)?;
        Ok(np1(
            py,
            &self.model()?.row_errors(&rows).map_err(value_err)?,
        ))
    }

    /// Reconstruction error of one chunk ``X``: a dict with ``n``, ``value`` (mean row
    /// error), ``std``, ``sampling_error``, ``lower_confidence``, ``upper_confidence``.
    fn chunk_error<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = rows_f64("X", x)?;
        let c = self.model()?.chunk_error(&rows).map_err(value_err)?;
        let d = PyDict::new(py);
        d.set_item("n", c.n)?;
        d.set_item("value", c.value)?;
        d.set_item("std", c.std)?;
        d.set_item("sampling_error", c.sampling_error)?;
        d.set_item("lower_confidence", c.lower_confidence)?;
        d.set_item("upper_confidence", c.upper_confidence)?;
        Ok(d)
    }

    /// Alert thresholds from the chunk values of the reference period (NannyML's
    /// ``StandardDeviationThreshold``: mean -/+ 3 population standard deviations; a
    /// lower bound below 0 is dropped). Returns ``{"lower": ..., "upper": ...}``.
    ///
    /// Parameters
    /// ----------
    /// reference_chunk_values : array-like
    ///     One ``value`` per reference chunk (NaN ignored).
    /// method : {"std", "constant", "relative"}, default "std"
    /// lower, upper : float or None, default 3.0
    ///     Multipliers (``"std"``), bounds (``"constant"``) or shares of |mean|
    ///     (``"relative"``); ``None`` gives no bound on that side.
    #[pyo3(signature = (reference_chunk_values, method="std", lower=Some(3.0), upper=Some(3.0)))]
    fn thresholds<'py>(
        &self,
        py: Python<'py>,
        reference_chunk_values: &Bound<'py, PyAny>,
        method: &str,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let v = vec_f64("reference_chunk_values", reference_chunk_values)?;
        let m = threshold_method(method, lower, upper)?;
        let band = reconstruction_thresholds(&v, &m).map_err(value_err)?;
        band_dict(py, &band)
    }

    /// Whether the model has been fitted.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Number of principal components kept.
    #[getter]
    fn n_components(&self) -> PyResult<usize> {
        Ok(self.model()?.n_components)
    }

    /// Number of features.
    #[getter]
    fn n_features(&self) -> PyResult<usize> {
        Ok(self.model()?.pca.center.len())
    }

    /// Whether missing values are imputed with the reference means.
    #[getter]
    fn impute_nan(&self) -> bool {
        self.impute_nan
    }

    /// Reference column means (also the imputation values).
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.pca.center))
    }

    /// Reference column standard deviations (``None`` when ``scale=False``).
    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        Ok(self.model()?.pca.scale.as_ref().map(|s| np1(py, s)))
    }

    /// Standard deviations of the kept components.
    #[getter]
    fn sdev<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.pca.sdev))
    }

    /// Loadings of the kept components, ``(n_features, n_components)``.
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        np2(py, &self.model()?.pca.rotation)
    }

    /// Share of the total variance per kept component.
    #[getter]
    fn explained_variance_ratio<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(np1(py, &self.model()?.pca.explained_variance_ratio))
    }

    /// Rebuild a fitted model from ``to_dict()`` output (keys ``center``, ``scale``,
    /// ``sdev``, ``rotation``, ``explained_variance_ratio``, ``n_components``,
    /// ``impute_nan``).
    #[staticmethod]
    fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        check_fitted_dict("ReconstructionDrift", d)?;
        let pca = pca_from_dict("ReconstructionDrift", d)?;
        let k: usize = item(d, "n_components")?.extract()?;
        let impute_nan: bool = item(d, "impute_nan")?.extract()?;
        let scale = pca.scale.is_some();
        let model = ReconstructionModel::from_parts(pca, k, impute_nan).map_err(value_err)?;
        Ok(Self {
            selection: ComponentSelection::Fixed(k),
            scale,
            impute_nan,
            fitted: Some(model),
        })
    }

    /// Short summary of the fitted reference.
    fn summary(&self) -> PyResult<String> {
        let m = self.model()?;
        let kept: f64 = m.pca.explained_variance_ratio.iter().sum();
        Ok(format!(
            "ReconstructionDrift\n===================\nfeatures: {}\ncomponents kept: {}\n\
             explained variance kept: {:.6}\nscaled: {}\nimpute_nan: {}\n",
            m.pca.center.len(),
            m.n_components,
            kept,
            m.pca.scale.is_some(),
            m.impute_nan
        ))
    }

    /// Concise representation.
    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        crate::pymodels::ergonomics::repr(slf.as_any())
    }

    /// Return the fitted state as a plain Python ``dict`` (``{"fitted": False}`` if
    /// unfitted); ``from_dict`` rebuilds the model from it.
    fn to_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        crate::pymodels::ergonomics::to_dict(slf.as_any())
    }
}
