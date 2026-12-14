//! PyO3 wrapper for the Cox proportional hazards model (`CoxPH`).

use faer::Mat;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use anofox_regression::survival::cox::{coxph, CoxFit, CoxInput, CoxOptions};

use crate::expressions::{chisq_p_value, cox_normal_crit, parse_cox_ties, parse_zph_transform};
use crate::utils::{IntoNumpy, ToFaer};

/// Cox proportional hazards regression, as R's ``survival::coxph``.
///
/// The partial likelihood is maximised by Newton–Raphson with step halving,
/// with Efron (default) or Breslow handling of tied event times, case
/// weights, offsets, strata (separate baseline hazards), counting-process
/// ``(entry, time]`` data for left truncation and time-dependent covariates,
/// and an optional ridge penalty ``ridge/2 * sum(beta**2)``.
///
/// Parameters
/// ----------
/// ties : {"efron", "breslow"}, default "efron"
///     Handling of tied event times.
/// ridge : float, default 0.0
///     Ridge penalty ``λ`` (R's ``ridge(..., theta = λ, scale = FALSE)``).
/// max_iter : int, default 20
///     Maximum Newton iterations (``coxph.control(iter.max)``).
/// tol : float, default 1e-9
///     Convergence tolerance ``|1 - ℓ_old/ℓ_new|`` (``coxph.control(eps)``).
/// confidence_level : float, default 0.95
///     Level of the coefficient intervals and predicted survival limits.
/// timefix : bool, default True
///     Merge near-equal times as R's ``Surv(..., timefix = TRUE)``.
///
/// Notes
/// -----
/// The model has no intercept (the baseline hazard absorbs it). ``event``
/// passed to ``fit`` must be 0/1; any other value (e.g. R's 1/2 coding)
/// raises ``ValueError``. Validated against R ``survival::coxph``,
/// ``residuals.coxph``, ``cox.zph``, ``survfit.coxph`` and ``rms::cph`` on the
/// `anofox-regression` 0.12.2 reference fixtures (lung and Stanford heart
/// data).
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import CoxPH
/// >>>
/// >>> model = CoxPH(ties="efron").fit(x, time, event)
/// >>> model.hazard_ratios
/// >>> model.cox_zph()["global_p_value"]
#[pyclass(name = "CoxPH")]
pub struct PyCoxPH {
    options: CoxOptions,
    confidence_level: f64,
    /// Sorted distinct strata labels of the fit (code = position).
    strata_labels: Vec<i64>,
    n_rows: usize,
    fitted: Option<CoxFit>,
}

impl PyCoxPH {
    fn fit_ref(&self) -> PyResult<&CoxFit> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("CoxPH"))
    }
}

fn opt_vec(
    v: Option<PyReadonlyArray1<'_, f64>>,
    n: usize,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    match v {
        None => Ok(None),
        Some(a) => {
            let v: Vec<f64> = a.as_array().iter().copied().collect();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "{name} has {} entries but x/time have {n} rows",
                    v.len()
                )));
            }
            Ok(Some(v))
        }
    }
}

fn arr<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

#[pymethods]
impl PyCoxPH {
    #[new]
    #[pyo3(signature = (
        ties="efron",
        ridge=0.0,
        max_iter=20,
        tol=1e-9,
        confidence_level=0.95,
        timefix=true
    ))]
    fn new(
        ties: &str,
        ridge: f64,
        max_iter: usize,
        tol: f64,
        confidence_level: f64,
        timefix: bool,
    ) -> PyResult<Self> {
        if max_iter < 1 {
            return Err(PyValueError::new_err(format!(
                "max_iter must be >= 1, got {max_iter}"
            )));
        }
        if tol.is_nan() || tol <= 0.0 {
            return Err(PyValueError::new_err(format!("tol must be > 0, got {tol}")));
        }
        if ridge.is_nan() || ridge < 0.0 {
            return Err(PyValueError::new_err(format!(
                "ridge must be >= 0, got {ridge}"
            )));
        }
        if !(confidence_level > 0.0 && confidence_level < 1.0) {
            return Err(PyValueError::new_err(format!(
                "confidence_level must be in (0, 1), got {confidence_level}"
            )));
        }
        let options = CoxOptions::default()
            .ties(parse_cox_ties(ties).map_err(PyValueError::new_err)?)
            .ridge(ridge)
            .max_iter(max_iter)
            .eps(tol)
            .conf_level(confidence_level)
            .timefix(timefix);
        Ok(Self {
            options,
            confidence_level,
            strata_labels: Vec::new(),
            n_rows: 0,
            fitted: None,
        })
    }

    /// Fit the model.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     Covariates (no intercept column).
    /// time : array-like of shape (n_samples,)
    ///     Event / censoring (stop) times.
    /// event : array-like of shape (n_samples,)
    ///     1 (or True) for an observed event, 0 for a censored row.
    /// entry : array-like, optional
    ///     Entry (start) times for counting-process ``(entry, time]`` data.
    /// weights : array-like, optional
    ///     Case weights.
    /// offset : array-like, optional
    ///     Offsets added to the linear predictor.
    /// strata : array-like of int, optional
    ///     Stratum labels (separate baseline hazard per stratum).
    ///
    /// Returns
    /// -------
    /// CoxPH
    ///     The fitted model (``self``).
    #[pyo3(signature = (x, time, event, entry=None, weights=None, offset=None, strata=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        time: PyReadonlyArray1<'py, f64>,
        event: Vec<f64>,
        entry: Option<PyReadonlyArray1<'py, f64>>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
        strata: Option<Vec<i64>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        crate::pymodels::errors::validate_xy("CoxPH", &x, &time)?;
        let n = time.shape()[0];
        if event.len() != n {
            return Err(PyValueError::new_err(format!(
                "event has {} entries but x/time have {n} rows",
                event.len()
            )));
        }
        let mut ev = Vec::with_capacity(n);
        for (i, &v) in event.iter().enumerate() {
            if v == 0.0 || v == 1.0 {
                ev.push(v == 1.0);
            } else {
                return Err(PyValueError::new_err(format!(
                    "event[{i}] must be 0 or 1 (got {v}); R's 1/2 coding is not accepted"
                )));
            }
        }
        let t: Vec<f64> = time.as_array().iter().copied().collect();
        let entry = opt_vec(entry, n, "entry")?;
        let weights = opt_vec(weights, n, "weights")?;
        let offset = opt_vec(offset, n, "offset")?;
        let (codes, labels) = match strata {
            None => (None, Vec::new()),
            Some(s) => {
                if s.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "strata has {} entries but x/time have {n} rows",
                        s.len()
                    )));
                }
                let mut labels = s.clone();
                labels.sort_unstable();
                labels.dedup();
                let codes: Vec<usize> = s
                    .iter()
                    .map(|l| labels.binary_search(l).unwrap_or(0))
                    .collect();
                (Some(codes), labels)
            }
        };
        let mut input = CoxInput::new(&t, &ev);
        if let Some(v) = entry.as_deref() {
            input = input.entry(v);
        }
        if let Some(v) = weights.as_deref() {
            input = input.weights(v);
        }
        if let Some(v) = offset.as_deref() {
            input = input.offset(v);
        }
        if let Some(v) = codes.as_deref() {
            input = input.strata(v);
        }
        let fit = coxph(&x.to_faer(), &input, &slf.options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        slf.fitted = Some(fit);
        slf.strata_labels = labels;
        slf.n_rows = n;
        Ok(slf)
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Log hazard ratios.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.fit_ref()?.coefficients))
    }

    /// Model-based standard errors (inverse information; R's ``se(coef)``).
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.fit_ref()?.std_errors))
    }

    /// Wald z statistics.
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.fit_ref()?.z))
    }

    /// Two-sided p-values of the Wald z statistics.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.fit_ref()?.p_values))
    }

    /// Lower confidence limits of the coefficients (log-hazard scale).
    #[getter]
    fn conf_interval_lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let f = self.fit_ref()?;
        let z = cox_normal_crit(self.confidence_level);
        let v: Vec<f64> = f
            .coefficients
            .iter()
            .zip(&f.std_errors)
            .map(|(b, s)| b - z * s)
            .collect();
        Ok(arr(py, &v))
    }

    /// Upper confidence limits of the coefficients (log-hazard scale).
    #[getter]
    fn conf_interval_upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let f = self.fit_ref()?;
        let z = cox_normal_crit(self.confidence_level);
        let v: Vec<f64> = f
            .coefficients
            .iter()
            .zip(&f.std_errors)
            .map(|(b, s)| b + z * s)
            .collect();
        Ok(arr(py, &v))
    }

    /// Hazard ratios ``exp(coefficients)``.
    #[getter]
    fn hazard_ratios<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<f64> = self
            .fit_ref()?
            .coefficients
            .iter()
            .map(|b| b.exp())
            .collect();
        Ok(arr(py, &v))
    }

    /// Log partial likelihood at the estimate (unpenalised).
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.loglik.1)
    }

    /// Log partial likelihood at ``beta = 0``.
    #[getter]
    fn null_log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.loglik.0)
    }

    /// Likelihood-ratio chi-square ``2 (ℓ̂ - ℓ₀)``.
    #[getter]
    fn lr_test(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.lr_test)
    }

    /// p-value of the likelihood-ratio test.
    #[getter]
    fn lr_p_value(&self) -> PyResult<f64> {
        let f = self.fit_ref()?;
        Ok(chisq_p_value(f.lr_test, f.df))
    }

    /// Wald chi-square (model-based covariance).
    #[getter]
    fn wald_test(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.wald_test)
    }

    /// p-value of the Wald test.
    #[getter]
    fn wald_p_value(&self) -> PyResult<f64> {
        let f = self.fit_ref()?;
        Ok(chisq_p_value(f.wald_test, f.df))
    }

    /// Score (log-rank) chi-square at ``beta = 0``.
    #[getter]
    fn score_test(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.score_test)
    }

    /// p-value of the score test.
    #[getter]
    fn score_p_value(&self) -> PyResult<f64> {
        let f = self.fit_ref()?;
        Ok(chisq_p_value(f.score_test, f.df))
    }

    /// Degrees of freedom of the global tests (number of covariates).
    #[getter]
    fn df(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.df)
    }

    /// Number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.n)
    }

    /// Number of events.
    #[getter]
    fn n_events(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.n_events)
    }

    /// Newton iterations used.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.iterations)
    }

    /// Whether the Newton iteration converged.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fit_ref()?.converged)
    }

    /// Harrell's C (``coxph``'s ``concordance``).
    #[getter]
    fn concordance(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.concordance())
    }

    /// Somers' Dxy ``2 (C - 1/2)`` (``rms::cph``).
    #[getter]
    fn dxy(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.dxy())
    }

    /// ``rms::cph``'s R² ``(1 - exp(-LR/n)) / (1 - exp(2 ℓ₀ / n))``.
    #[getter]
    fn r_squared(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.r2())
    }

    /// Linear predictors ``x beta + offset`` of the fitted rows (uncentred).
    #[getter]
    fn linear_predictors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &self.fit_ref()?.linear_predictors()))
    }

    /// Covariance of the coefficients (inverse of the penalised information).
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok((&self.fit_ref()?.var).into_numpy(py))
    }

    /// Uncentred linear predictor ``x beta`` (plus ``offset`` when given) for
    /// new covariate rows.
    #[pyo3(signature = (x, offset=None))]
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let f = self.fit_ref()?;
        let xm = x.to_faer();
        if xm.ncols() != f.df {
            return Err(PyValueError::new_err(format!(
                "x has {} columns but the model has {}",
                xm.ncols(),
                f.df
            )));
        }
        let off = opt_vec(offset, xm.nrows(), "offset")?;
        let v: Vec<f64> = (0..xm.nrows())
            .map(|i| {
                (0..f.df)
                    .map(|j| xm[(i, j)] * f.coefficients[j])
                    .sum::<f64>()
                    + off.as_ref().map_or(0.0, |o| o[i])
            })
            .collect();
        Ok(arr(py, &v))
    }

    /// Relative risk ``exp(x beta)`` for new covariate rows.
    fn predict_risk<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let lp = self.predict_linear(py, x, None)?;
        let v: Vec<f64> = lp.to_vec()?.iter().map(|v| v.exp()).collect();
        Ok(arr(py, &v))
    }

    /// Predicted survival curve for one covariate row, as
    /// ``survfit(fit, newdata)``.
    ///
    /// Parameters
    /// ----------
    /// x0 : array-like of shape (n_features,)
    ///     One covariate row (uncentred).
    /// stratum : int, optional
    ///     Stratum label (required for a stratified fit).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``time``, ``n_risk``, ``cumhaz``, ``surv``, ``std_err`` (of the
    ///     cumulative hazard), ``lower`` and ``upper`` (log-scale limits).
    #[pyo3(signature = (x0, stratum=None))]
    fn predict_survival<'py>(
        &self,
        py: Python<'py>,
        x0: Vec<f64>,
        stratum: Option<i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f = self.fit_ref()?;
        let code = match stratum {
            None => None,
            Some(s) => Some(
                self.strata_labels
                    .binary_search(&s)
                    .map_err(|_| PyValueError::new_err(format!("unknown stratum {s}")))?,
            ),
        };
        let c = f
            .predict_survival(&x0, code)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("time", arr(py, &c.time))?;
        d.set_item("n_risk", arr(py, &c.n_risk))?;
        d.set_item("cumhaz", arr(py, &c.cumhaz))?;
        d.set_item("surv", arr(py, &c.surv))?;
        d.set_item("std_err", arr(py, &c.std_err))?;
        d.set_item("lower", arr(py, &c.lower))?;
        d.set_item("upper", arr(py, &c.upper))?;
        Ok(d)
    }

    /// Residuals of the fit, as ``residuals.coxph``.
    ///
    /// Parameters
    /// ----------
    /// type : {"martingale", "deviance", "score", "schoenfeld", "scaledsch",
    ///         "dfbeta", "dfbetas"}, default "martingale"
    ///     Residual type. ``martingale``/``deviance`` are 1-D (one per row);
    ///     ``score``/``dfbeta``/``dfbetas`` are ``(n, p)``; ``schoenfeld`` and
    ///     ``scaledsch`` are ``(n_events, p)``, ordered by stratum and time.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    #[pyo3(signature = (r#type="martingale"))]
    fn residuals<'py>(&self, py: Python<'py>, r#type: &str) -> PyResult<Py<PyAny>> {
        let f = self.fit_ref()?;
        let m: Mat<f64> = match r#type.to_ascii_lowercase().as_str() {
            "martingale" => return Ok(arr(py, &f.martingale_residuals()).into_any().unbind()),
            "deviance" => return Ok(arr(py, &f.deviance_residuals()).into_any().unbind()),
            "score" => f.score_residuals(),
            "schoenfeld" => f.schoenfeld_residuals(false).2,
            "scaledsch" | "scaled_schoenfeld" => f.schoenfeld_residuals(true).2,
            "dfbeta" => f.dfbeta(),
            "dfbetas" => f.dfbetas(),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown residual type '{other}' (expected 'martingale', 'deviance', \
                     'score', 'schoenfeld', 'scaledsch', 'dfbeta' or 'dfbetas')"
                )))
            }
        };
        Ok((&m).into_numpy(py).into_any().unbind())
    }

    /// Cluster-robust covariance, as ``coxph(..., cluster = id)``: the
    /// sandwich of the weighted score residuals summed within clusters.
    /// Pass ``np.arange(n)`` for ``coxph(..., robust = TRUE)``.
    ///
    /// Parameters
    /// ----------
    /// clusters : array-like of int, shape (n_samples,)
    ///     Cluster labels of the fitted rows.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(p, p)`` covariance.
    fn robust_vcov<'py>(
        &self,
        py: Python<'py>,
        clusters: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let f = self.fit_ref()?;
        let codes = crate::pymodels::surface::cluster_codes(clusters)?;
        if codes.len() != 1 {
            return Err(PyValueError::new_err(
                "CoxPH.robust_vcov takes one clustering dimension (a 1-D array)",
            ));
        }
        crate::pymodels::surface::check_cluster_rows(&codes, self.n_rows)?;
        let v = f
            .robust_vcov(&codes[0])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((&v).into_numpy(py))
    }

    /// Grambsch–Therneau test of proportional hazards (``cox.zph``,
    /// survival >= 3).
    ///
    /// Parameters
    /// ----------
    /// transform : {"km", "rank", "identity", "log"}, default "km"
    ///     Time transformation.
    /// terms : list of list of int, optional
    ///     Column groups tested jointly (one test per covariate when None).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``chisq``, ``df``, ``p_value`` (one per term), ``global_chisq``,
    ///     ``global_df``, ``global_p_value``, and the plotting data ``x``
    ///     (transformed event times), ``time`` and ``y`` (scaled Schoenfeld
    ///     residuals, ``(n_events, p)``).
    #[pyo3(signature = (transform="km", terms=None))]
    fn cox_zph<'py>(
        &self,
        py: Python<'py>,
        transform: &str,
        terms: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f = self.fit_ref()?;
        let tr = parse_zph_transform(transform).map_err(PyValueError::new_err)?;
        let z = f
            .cox_zph(tr, terms.as_deref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        let chisq: Vec<f64> = z.terms.iter().map(|t| t.chisq).collect();
        let df: Vec<usize> = z.terms.iter().map(|t| t.df).collect();
        let p: Vec<f64> = z.terms.iter().map(|t| t.p_value).collect();
        d.set_item("chisq", arr(py, &chisq))?;
        d.set_item("df", PyArray1::from_vec(py, df))?;
        d.set_item("p_value", arr(py, &p))?;
        d.set_item("global_chisq", z.global.chisq)?;
        d.set_item("global_df", z.global.df)?;
        d.set_item("global_p_value", z.global.p_value)?;
        d.set_item("x", arr(py, &z.x))?;
        d.set_item("time", arr(py, &z.time))?;
        d.set_item("y", (&z.y).into_numpy(py))?;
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
