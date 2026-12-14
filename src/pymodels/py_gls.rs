//! PyO3 wrapper for generalized least squares (`GLS`, R's `nlme::gls`).

use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::solvers::{FittedGls, GlsResidualType, IterativeFit};

use crate::expressions::{check_gls_variance, gls_builder, gls_variance};
use crate::pymodels::py_ordinal::py_label_codes;
use crate::utils::{IntoNumpy, ToFaer};

fn arr<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

fn col_vec(c: &Col<f64>) -> Vec<f64> {
    c.iter().copied().collect()
}

fn parse_residual_type(s: &str) -> PyResult<GlsResidualType> {
    match s.to_ascii_lowercase().as_str() {
        "response" => Ok(GlsResidualType::Response),
        "pearson" => Ok(GlsResidualType::Pearson),
        "normalized" => Ok(GlsResidualType::Normalized),
        other => Err(PyValueError::new_err(format!(
            "unknown residual type '{other}' (expected 'response', 'pearson' or 'normalized')"
        ))),
    }
}

/// Generalized least squares for correlated (longitudinal / grouped) data,
/// as R's ``nlme::gls``.
///
/// The Gaussian linear model ``y = X beta + e`` in which the errors of one
/// group (subject) are correlated, ``Var(e_g) = sigma^2 A_g R_g A_g``, with
/// ``R_g`` from ``correlation`` and the diagonal ``A_g`` from ``variance``.
/// Different groups are independent. The variance–covariance parameters
/// maximise the REML (default) or ML log-likelihood in nlme's
/// parameterisation.
///
/// Parameters
/// ----------
/// correlation : str, default "independent"
///     ``"independent"``, ``"compound_symmetry"`` (``corCompSymm``),
///     ``"ar1"`` (``corAR1``, integer times), ``"car1"`` (``corCAR1``),
///     ``"exponential"`` / ``"gaussian"`` / ``"linear"`` / ``"spherical"``
///     (``corExp`` / ``corGaus`` / ``corLin`` / ``corSpher``) or
///     ``"unstructured"`` (``corSymm``).
/// nugget : bool, default False
///     Estimate a nugget effect (spatial structures only).
/// variance : {"constant", "ident", "power", "exponential"}, default "constant"
///     Variance function (``varIdent`` / ``varPower`` / ``varExp``); the
///     non-constant ones need ``variance_covariate`` in ``fit``.
/// method : {"reml", "ml"}, default "reml"
///     Estimation method (use ``"ml"`` to compare fixed effects by LR).
/// with_intercept : bool, default True
///     Prepend an intercept column.
/// confidence_level : float, default 0.95
///     Level of the coefficient and variance-parameter intervals.
/// max_iter : int, default 500
///     Maximum L-BFGS iterations for the variance–covariance parameters.
///
/// Notes
/// -----
/// Validated against ``nlme::gls`` (every correlation structure, varIdent /
/// varPower / varExp, REML and ML, ``intervals``, residuals, ``Variogram``
/// and ``predict``) on the ``anofox-regression`` 0.12.2 reference fixtures.
///
/// Examples
/// --------
/// >>> from polars_statistics import GLS
/// >>> model = GLS(correlation="car1").fit(x, y, groups=subject, time=time)
/// >>> model.coefficients, model.correlation_params
#[pyclass(name = "GLS")]
pub struct PyGLS {
    correlation: String,
    nugget: bool,
    variance: String,
    method: String,
    with_intercept: bool,
    confidence_level: f64,
    max_iter: usize,
    time: Option<Vec<f64>>,
    n_groups: usize,
    n_observations: usize,
    fitted: Option<FittedGls>,
}

impl PyGLS {
    fn fit_ref(&self) -> PyResult<&FittedGls> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("GLS"))
    }

    fn x_new(&self, x: PyReadonlyArray2<'_, f64>) -> PyResult<Mat<f64>> {
        let xm = x.to_faer();
        let p = self.fit_ref()?.coefficients().nrows() - usize::from(self.with_intercept);
        if xm.ncols() != p {
            return Err(PyValueError::new_err(format!(
                "x has {} columns but the model has {p} (without the intercept)",
                xm.ncols()
            )));
        }
        Ok(xm)
    }
}

#[pymethods]
impl PyGLS {
    #[new]
    #[pyo3(signature = (
        correlation="independent",
        nugget=false,
        variance="constant",
        method="reml",
        with_intercept=true,
        confidence_level=0.95,
        max_iter=500
    ))]
    fn new(
        correlation: &str,
        nugget: bool,
        variance: &str,
        method: &str,
        with_intercept: bool,
        confidence_level: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        gls_builder(
            correlation,
            nugget,
            method,
            with_intercept,
            confidence_level,
            max_iter,
        )
        .map_err(PyValueError::new_err)?;
        check_gls_variance(variance).map_err(PyValueError::new_err)?;
        Ok(Self {
            correlation: correlation.to_string(),
            nugget,
            variance: variance.to_string(),
            method: method.to_string(),
            with_intercept,
            confidence_level,
            max_iter,
            time: None,
            n_groups: 0,
            n_observations: 0,
            fitted: None,
        })
    }

    /// Fit the model.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     Fixed-effects design without an intercept column.
    /// y : array-like of shape (n_samples,)
    /// groups : array-like of shape (n_samples,)
    ///     Group (subject) label of each row (ints or strings); errors of
    ///     different groups are independent.
    /// time : array-like of shape (n_samples,), optional
    ///     Time / position of each row for the AR(1), CAR(1), spatial and
    ///     unstructured structures (default: the position within the group,
    ///     ``form = ~ 1 | id``).
    /// variance_covariate : array-like of shape (n_samples,), optional
    ///     Stratum labels for ``variance="ident"`` (the first row's stratum is
    ///     the reference) or the covariate ``v`` of ``"power"``
    ///     (``|v|^delta``) / ``"exponential"`` (``exp(delta v)``).
    ///
    /// Returns
    /// -------
    /// GLS
    #[pyo3(signature = (x, y, groups, time=None, variance_covariate=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        groups: &Bound<'py, PyAny>,
        time: Option<PyReadonlyArray1<'py, f64>>,
        variance_covariate: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("GLS", &x, &y)?;
        let xm = x.to_faer();
        let yc: Col<f64> = y.to_faer();
        let n = xm.nrows();
        let group = py_label_codes(groups, "groups")?;
        if group.len() != n {
            return Err(PyValueError::new_err(format!(
                "groups has {} entries but x has {n} rows",
                group.len()
            )));
        }
        let t: Option<Vec<f64>> = time.map(|t| t.as_array().to_vec());
        if let Some(t) = &t {
            if t.len() != n {
                return Err(PyValueError::new_err(format!(
                    "time has {} entries but x has {n} rows",
                    t.len()
                )));
            }
        }
        let needs = check_gls_variance(&slf.variance).map_err(PyValueError::new_err)?;
        let (strata, cov) = match (needs, variance_covariate) {
            (false, None) => (None, None),
            (false, Some(_)) => {
                return Err(PyValueError::new_err(format!(
                    "variance=\"{}\" takes no variance_covariate",
                    slf.variance
                )))
            }
            (true, None) => {
                return Err(PyValueError::new_err(format!(
                    "variance=\"{}\" needs variance_covariate",
                    slf.variance
                )))
            }
            (true, Some(v)) => {
                if slf.variance.eq_ignore_ascii_case("ident") {
                    (Some(py_label_codes(v, "variance_covariate")?), None)
                } else {
                    (None, Some(v.extract::<Vec<f64>>()?))
                }
            }
        };
        let len = strata.as_ref().map(Vec::len).or(cov.as_ref().map(Vec::len));
        if let Some(len) = len.filter(|&l| l != n) {
            return Err(PyValueError::new_err(format!(
                "variance_covariate has {len} entries but x has {n} rows"
            )));
        }
        let variance = gls_variance(&slf.variance, strata, cov).map_err(PyValueError::new_err)?;
        let reg = gls_builder(
            &slf.correlation,
            slf.nugget,
            &slf.method,
            slf.with_intercept,
            slf.confidence_level,
            slf.max_iter,
        )
        .map_err(PyValueError::new_err)?
        .variance(variance)
        .build();
        let fit = reg
            .fit(&xm, &yc, &group, t.as_deref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut distinct = group.clone();
        distinct.sort_unstable();
        distinct.dedup();
        slf.n_groups = distinct.len();
        slf.n_observations = n;
        slf.time = t;
        slf.fitted = Some(fit);
        Ok(slf)
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Coefficients, intercept first when fitted with one.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.coefficients())))
    }

    /// Standard errors of the coefficients.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.std_errors())))
    }

    /// t statistics.
    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.t_values())))
    }

    /// Two-sided p-values on ``N - p`` d.f. (``summary.gls``).
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.p_values())))
    }

    /// Lower confidence limits of the coefficients
    /// (``intervals(fit, which="coef")``).
    #[getter]
    fn conf_interval_lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.conf_int().0)))
    }

    /// Upper confidence limits of the coefficients.
    #[getter]
    fn conf_interval_upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.conf_int().1)))
    }

    /// Covariance of the coefficients ``sigma^2 (X' Lambda^-1 X)^-1``.
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.fit_ref()?.vcov().into_numpy(py))
    }

    /// Residual standard error ``sigma``.
    #[getter]
    fn sigma(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.sigma())
    }

    /// Maximised REML or ML log-likelihood (``logLik``).
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.log_likelihood())
    }

    /// AIC.
    #[getter]
    fn aic(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.aic())
    }

    /// BIC (``N - p`` observations for REML).
    #[getter]
    fn bic(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.bic())
    }

    /// Number of estimated parameters (coefficients + variance–covariance
    /// parameters + sigma).
    #[getter]
    fn n_params(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.n_params())
    }

    /// Residual degrees of freedom ``N - p``.
    #[getter]
    fn df_residual(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.df_residual())
    }

    /// Correlation parameters on their natural scale: ``rho`` (compound
    /// symmetry), ``phi`` (AR(1), CAR(1)), ``range`` (+ ``nugget``) (spatial)
    /// or the correlations ``r_12, r_13, ..., r_23, ...`` (unstructured).
    #[getter]
    fn correlation_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<f64> = self
            .fit_ref()?
            .correlation_params()
            .iter()
            .copied()
            .collect();
        Ok(arr(py, &v))
    }

    /// Variance-function parameters: the SD ratios of the non-reference
    /// strata (``ident``) or ``delta`` (``power`` / ``exponential``).
    #[getter]
    fn variance_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<f64> = self.fit_ref()?.variance_params().iter().copied().collect();
        Ok(arr(py, &v))
    }

    /// Fitted values ``X beta``.
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.fitted_values())))
    }

    /// Number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        self.fit_ref()?;
        Ok(self.n_observations)
    }

    /// Number of groups.
    #[getter]
    fn n_groups(&self) -> PyResult<usize> {
        self.fit_ref()?;
        Ok(self.n_groups)
    }

    /// L-BFGS iterations for the variance–covariance parameters.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.iterations())
    }

    /// Whether the variance–covariance optimisation converged.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fit_ref()?.converged())
    }

    /// Residuals on the given scale (``resid(fit, type=)``).
    ///
    /// Parameters
    /// ----------
    /// type : {"response", "pearson", "normalized"}, default "normalized"
    #[pyo3(signature = (r#type="normalized"))]
    fn residuals<'py>(&self, py: Python<'py>, r#type: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let kind = parse_residual_type(r#type)?;
        Ok(arr(py, &col_vec(self.fit_ref()?.residuals(kind))))
    }

    /// Approximate intervals of the variance–covariance parameters
    /// (``intervals(fit, which="var-cov")``).
    ///
    /// Returns
    /// -------
    /// dict or None
    ///     ``correlation`` and ``variance`` (each a ``(m, 3)`` array of
    ///     ``lower, estimate, upper``) and ``sigma`` (``(lower, estimate,
    ///     upper)``); ``None`` when the Hessian is not negative definite.
    fn var_cov_intervals<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(iv) = self.fit_ref()?.var_cov_intervals() else {
            return Ok(None);
        };
        let rows = |v: &[anofox_regression::solvers::gls::Interval]| -> Mat<f64> {
            Mat::from_fn(v.len(), 3, |i, j| {
                [v[i].lower, v[i].estimate, v[i].upper][j]
            })
        };
        let d = PyDict::new(py);
        d.set_item("correlation", (&rows(&iv.correlation)).into_numpy(py))?;
        d.set_item("variance", (&rows(&iv.variance)).into_numpy(py))?;
        d.set_item("sigma", (iv.sigma.lower, iv.sigma.estimate, iv.sigma.upper))?;
        Ok(Some(d))
    }

    /// Predicted means for new rows of ``x`` (without the intercept column).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = self.x_new(x)?;
        Ok(arr(py, &col_vec(&self.fit_ref()?.predict(&xm))))
    }

    /// Predicted means and their standard errors ``sqrt(x' V x)``.
    ///
    /// Returns
    /// -------
    /// tuple of numpy.ndarray
    ///     ``(mean, se)``.
    #[allow(clippy::type_complexity)]
    fn predict_with_se<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let xm = self.x_new(x)?;
        let (m, se) = self.fit_ref()?.predict_with_se(&xm);
        Ok((arr(py, &col_vec(&m)), arr(py, &col_vec(&se))))
    }

    /// Empirical semivariogram of the residuals against the within-group
    /// distance ``|t_i - t_j|`` (``Variogram(fit, form = ~ t | id)``).
    ///
    /// Parameters
    /// ----------
    /// time : array-like, optional
    ///     Time of each fitted row (default: the ``time`` given to ``fit``).
    /// type : {"response", "pearson", "normalized"}, default "normalized"
    ///     Residual scale.
    /// nint : int, default 20
    ///     Number of distance classes (nlme ``collapse = "quantiles"``).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``variog``, ``dist`` and ``n_pairs`` per distance class.
    #[pyo3(signature = (time=None, r#type="normalized", nint=20))]
    fn variogram<'py>(
        &self,
        py: Python<'py>,
        time: Option<PyReadonlyArray1<'py, f64>>,
        r#type: &str,
        nint: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let kind = parse_residual_type(r#type)?;
        let t: Vec<f64> = match time {
            Some(t) => t.as_array().to_vec(),
            None => self.time.clone().ok_or_else(|| {
                PyValueError::new_err("variogram needs time (none was given to fit)")
            })?,
        };
        let bins = self
            .fit_ref()?
            .variogram(&t, kind, nint)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        let v: Vec<f64> = bins.iter().map(|b| b.variog).collect();
        let dist: Vec<f64> = bins.iter().map(|b| b.dist).collect();
        let np: Vec<usize> = bins.iter().map(|b| b.n_pairs).collect();
        d.set_item("variog", arr(py, &v))?;
        d.set_item("dist", arr(py, &dist))?;
        d.set_item("n_pairs", PyArray1::from_vec(py, np))?;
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
