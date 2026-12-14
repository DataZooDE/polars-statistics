//! PyO3 wrappers for bootstrap methods.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use anofox_statistics::{CircularBlockBootstrap, MovingBlockBootstrap, StationaryBootstrap};

/// Stationary Bootstrap for time series data.
///
/// Generates bootstrap samples using random blocks of varying length.
/// Suitable for weakly stationary time series.
///
/// Parameters
/// ----------
/// expected_block_length : float
///     Expected length of blocks (typical: n^(1/3) where n is data length).
/// seed : int, optional
///     Random seed for reproducibility.
#[pyclass(name = "StationaryBootstrap")]
pub struct PyStationaryBootstrap {
    inner: StationaryBootstrap,
    expected_block_length: f64,
    seed: Option<u64>,
}

#[pymethods]
impl PyStationaryBootstrap {
    #[new]
    #[pyo3(signature = (expected_block_length, seed=None))]
    fn new(expected_block_length: f64, seed: Option<u64>) -> Self {
        Self {
            inner: StationaryBootstrap::new(expected_block_length, seed),
            expected_block_length,
            seed,
        }
    }

    /// Generate a single bootstrap sample.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// length : int, optional
    ///     Length of bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array
    ///     Bootstrap sample.
    #[pyo3(signature = (data, length=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        length: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let sample = self.inner.sample(&data_vec, n);
        PyArray1::from_vec(py, sample)
    }

    /// Generate multiple bootstrap samples.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// n_samples : int
    ///     Number of bootstrap samples to generate.
    /// length : int, optional
    ///     Length of each bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array of shape (n_samples, length)
    ///     Matrix of bootstrap samples.
    #[pyo3(signature = (data, n_samples, length=None))]
    fn samples<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        n_samples: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let samples = self.inner.samples(&data_vec, n, n_samples);

        PyArray2::from_vec2(py, &samples)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }
    /// Draw the bootstrap indices of a single sample.
    ///
    /// A new block starts at a uniform random index with probability
    /// ``1 / expected_block_length`` after every draw; otherwise the next index is the
    /// previous one plus 1, wrapping from ``n - 1`` to 0.
    ///
    /// The method draws from the same random stream as ``sample`` and ``samples``:
    /// every call advances it, so repeated calls give different indices, and
    /// ``sample(data)`` equals ``data[sample_indices(len(data))]`` on two objects
    /// built with the same seed.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     Length of the original series; indices lie in ``[0, n)``.
    /// length : int, optional
    ///     Number of indices to draw (default: ``n``).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of int64
    ///     Indices into the original series (empty if ``n`` or ``length`` is 0).
    #[pyo3(signature = (n, length=None))]
    fn sample_indices<'py>(
        &mut self,
        py: Python<'py>,
        n: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let idx = self.inner.sample_indices(n, length.unwrap_or(n));
        let out = idx
            .into_iter()
            .map(|i| i64::try_from(i).map_err(|e| PyValueError::new_err(e.to_string())))
            .collect::<PyResult<Vec<i64>>>()?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Expected (mean) block length passed at construction.
    #[getter]
    fn expected_block_length(&self) -> f64 {
        self.expected_block_length
    }

    /// Random seed passed at construction (``None`` if unseeded).
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Constructor-style repr, e.g. ``StationaryBootstrap(expected_block_length=..., seed=None)``.
    fn __repr__(&self) -> String {
        let seed = self
            .seed
            .map_or_else(|| "None".to_string(), |s| s.to_string());
        format!(
            "StationaryBootstrap(expected_block_length={:?}, seed={})",
            self.expected_block_length, seed
        )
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

/// Circular Block Bootstrap for time series data.
///
/// Generates bootstrap samples using fixed-length blocks with wrap-around.
///
/// Parameters
/// ----------
/// block_length : int
///     Length of each block.
/// seed : int, optional
///     Random seed for reproducibility.
#[pyclass(name = "CircularBlockBootstrap")]
pub struct PyCircularBlockBootstrap {
    inner: CircularBlockBootstrap,
    block_length: usize,
    seed: Option<u64>,
}

#[pymethods]
impl PyCircularBlockBootstrap {
    #[new]
    #[pyo3(signature = (block_length, seed=None))]
    fn new(block_length: usize, seed: Option<u64>) -> Self {
        Self {
            inner: CircularBlockBootstrap::new(block_length, seed),
            block_length,
            seed,
        }
    }

    /// Generate a single bootstrap sample.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// length : int, optional
    ///     Length of bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array
    ///     Bootstrap sample.
    #[pyo3(signature = (data, length=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        length: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let sample = self.inner.sample(&data_vec, n);
        PyArray1::from_vec(py, sample)
    }

    /// Generate multiple bootstrap samples.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// n_samples : int
    ///     Number of bootstrap samples to generate.
    /// length : int, optional
    ///     Length of each bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array of shape (n_samples, length)
    ///     Matrix of bootstrap samples.
    #[pyo3(signature = (data, n_samples, length=None))]
    fn samples<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        n_samples: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let samples = self.inner.samples(&data_vec, n, n_samples);

        PyArray2::from_vec2(py, &samples)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }
    /// Draw the bootstrap indices of a single sample.
    ///
    /// Blocks of ``block_length`` consecutive indices start at a uniform random
    /// index in ``[0, n)`` and wrap around from ``n - 1`` to 0; the last block is truncated
    /// to fill ``length``.
    ///
    /// The method draws from the same random stream as ``sample`` and ``samples``:
    /// every call advances it, so repeated calls give different indices, and
    /// ``sample(data)`` equals ``data[sample_indices(len(data))]`` on two objects
    /// built with the same seed.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     Length of the original series; indices lie in ``[0, n)``.
    /// length : int, optional
    ///     Number of indices to draw (default: ``n``).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of int64
    ///     Indices into the original series (empty if ``n`` or ``length`` is 0).
    #[pyo3(signature = (n, length=None))]
    fn sample_indices<'py>(
        &mut self,
        py: Python<'py>,
        n: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let idx = self.inner.sample_indices(n, length.unwrap_or(n));
        let out = idx
            .into_iter()
            .map(|i| i64::try_from(i).map_err(|e| PyValueError::new_err(e.to_string())))
            .collect::<PyResult<Vec<i64>>>()?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Fixed block length passed at construction.
    #[getter]
    fn block_length(&self) -> usize {
        self.block_length
    }

    /// Random seed passed at construction (``None`` if unseeded).
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Constructor-style repr, e.g. ``CircularBlockBootstrap(block_length=..., seed=None)``.
    fn __repr__(&self) -> String {
        let seed = self
            .seed
            .map_or_else(|| "None".to_string(), |s| s.to_string());
        format!(
            "CircularBlockBootstrap(block_length={}, seed={})",
            self.block_length, seed
        )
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

/// Moving Block Bootstrap for time series data.
///
/// Generates bootstrap samples by concatenating fixed-length blocks that start
/// uniformly at one of the ``n - block_length + 1`` positions keeping the block
/// inside the series (no wrap-around; Kuensch, 1989). This is the scheme of R's
/// ``MCS::MCSprocedure``. A block length of 1 is the IID bootstrap.
///
/// Parameters
/// ----------
/// block_length : int
///     Length of each block (values below 1 are treated as 1).
/// seed : int, optional
///     Random seed for reproducibility.
#[pyclass(name = "MovingBlockBootstrap")]
pub struct PyMovingBlockBootstrap {
    inner: MovingBlockBootstrap,
    block_length: usize,
    seed: Option<u64>,
}

#[pymethods]
impl PyMovingBlockBootstrap {
    #[new]
    #[pyo3(signature = (block_length, seed=None))]
    fn new(block_length: usize, seed: Option<u64>) -> Self {
        Self {
            inner: MovingBlockBootstrap::new(block_length, seed),
            block_length,
            seed,
        }
    }

    /// Generate a single bootstrap sample.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// length : int, optional
    ///     Length of bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array
    ///     Bootstrap sample.
    #[pyo3(signature = (data, length=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        length: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let sample = self.inner.sample(&data_vec, n);
        PyArray1::from_vec(py, sample)
    }

    /// Generate multiple bootstrap samples.
    ///
    /// Parameters
    /// ----------
    /// data : array-like
    ///     The original time series data.
    /// n_samples : int
    ///     Number of bootstrap samples to generate.
    /// length : int, optional
    ///     Length of each bootstrap sample (default: same as data).
    ///
    /// Returns
    /// -------
    /// array of shape (n_samples, length)
    ///     Matrix of bootstrap samples.
    #[pyo3(signature = (data, n_samples, length=None))]
    fn samples<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
        n_samples: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data_vec: Vec<f64> = data.as_array().to_vec();
        let n = length.unwrap_or(data_vec.len());
        let samples: Vec<Vec<f64>> = (0..n_samples)
            .map(|_| self.inner.sample(&data_vec, n))
            .collect();

        PyArray2::from_vec2(py, &samples)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }

    /// Draw the bootstrap indices of a single sample.
    ///
    /// Blocks of ``min(block_length, n)`` consecutive indices start uniformly at
    /// one of the ``n - k + 1`` positions that keep the block inside the series (no
    /// wrap-around); the last block is truncated to fill ``length``.
    ///
    /// The method draws from the same random stream as ``sample`` and ``samples``:
    /// every call advances it, so repeated calls give different indices, and
    /// ``sample(data)`` equals ``data[sample_indices(len(data))]`` on two objects
    /// built with the same seed.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     Length of the original series; indices lie in ``[0, n)``.
    /// length : int, optional
    ///     Number of indices to draw (default: ``n``).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of int64
    ///     Indices into the original series (empty if ``n`` or ``length`` is 0).
    #[pyo3(signature = (n, length=None))]
    fn sample_indices<'py>(
        &mut self,
        py: Python<'py>,
        n: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let idx = self.inner.sample_indices(n, length.unwrap_or(n));
        let out = idx
            .into_iter()
            .map(|i| i64::try_from(i).map_err(|e| PyValueError::new_err(e.to_string())))
            .collect::<PyResult<Vec<i64>>>()?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Fixed block length passed at construction.
    #[getter]
    fn block_length(&self) -> usize {
        self.block_length
    }

    /// Random seed passed at construction (``None`` if unseeded).
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Constructor-style repr, e.g. ``MovingBlockBootstrap(block_length=..., seed=None)``.
    fn __repr__(&self) -> String {
        let seed = self
            .seed
            .map_or_else(|| "None".to_string(), |s| s.to_string());
        format!(
            "MovingBlockBootstrap(block_length={}, seed={})",
            self.block_length, seed
        )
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
