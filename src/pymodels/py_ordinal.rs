//! PyO3 wrapper for cumulative link models (`Ordinal`, as `rms::orm` /
//! `MASS::polr`), plus the outcome-decoding helpers shared with
//! `ContinuationRatio` and `MultinomialLogistic`.

use faer::{Col, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use statrs::distribution::{ContinuousCDF, Normal};

use anofox_regression::inference::ClusterOptions;
use anofox_regression::solvers::{
    xmean_ordinaly, FittedOrdinal, IterativeFit, OrdinalLink, OrdinalRegressor,
};

use crate::expressions::{
    ordinal_link_name, parse_ordinal_link, parse_ordinal_quantile_method, DENSE_VCOV_MAX_INTERCEPTS,
};
use crate::utils::{IntoNumpy, ToFaer};

// ============================================================================
// Shared helpers
// ============================================================================

pub(crate) fn arr<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

pub(crate) fn col_vec(c: &Col<f64>) -> Vec<f64> {
    c.iter().copied().collect()
}

fn fmt_level(v: f64) -> String {
    format!("{v}")
}

pub(crate) fn normal_p(z: f64) -> f64 {
    match Normal::new(0.0, 1.0) {
        Ok(d) if z.is_finite() => 2.0 * d.cdf(-z.abs()),
        _ => f64::NAN,
    }
}

pub(crate) fn normal_crit(level: f64) -> f64 {
    Normal::new(0.0, 1.0)
        .map(|d| d.inverse_cdf(0.5 + level / 2.0))
        .unwrap_or(f64::NAN)
}

pub(crate) fn check_level(name: &str, level: f64) -> PyResult<()> {
    if level > 0.0 && level < 1.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be in (0, 1), got {level}"
        )))
    }
}

/// An outcome decoded for fitting: the numeric value of each row plus, for
/// a string outcome, the label of each code (`labels[code]`).
pub(crate) struct DecodedOutcome {
    pub values: Vec<f64>,
    pub labels: Option<Vec<String>>,
}

/// Decode a class / ordinal outcome.
///
/// A numeric array (or list) is used as is: its sorted distinct values are
/// the levels. Strings are coded `0..k-1`, in the order of `levels` when
/// given (every label must appear in it), else in sorted (lexicographic)
/// order.
pub(crate) fn decode_outcome(
    y: &Bound<'_, PyAny>,
    levels: Option<Vec<String>>,
) -> PyResult<DecodedOutcome> {
    if let Ok(a) = y.extract::<PyReadonlyArray1<'_, f64>>() {
        if levels.is_some() {
            return Err(PyValueError::new_err(
                "levels= orders string labels; a numeric outcome is ordered by its values",
            ));
        }
        return Ok(DecodedOutcome {
            values: a.as_array().to_vec(),
            labels: None,
        });
    }
    if let Ok(v) = y.extract::<Vec<String>>() {
        let order = match levels {
            Some(l) => {
                let mut seen = l.clone();
                seen.sort();
                seen.dedup();
                if seen.len() != l.len() {
                    return Err(PyValueError::new_err("levels contains duplicates"));
                }
                l
            }
            None => {
                let mut l = v.clone();
                l.sort();
                l.dedup();
                l
            }
        };
        let values = v
            .iter()
            .map(|s| {
                order
                    .iter()
                    .position(|l| l == s)
                    .map(|k| k as f64)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("label {s:?} is not in levels {order:?}"))
                    })
            })
            .collect::<PyResult<Vec<f64>>>()?;
        return Ok(DecodedOutcome {
            values,
            labels: Some(order),
        });
    }
    if let Ok(v) = y.extract::<Vec<f64>>() {
        if levels.is_some() {
            return Err(PyValueError::new_err(
                "levels= orders string labels; a numeric outcome is ordered by its values",
            ));
        }
        return Ok(DecodedOutcome {
            values: v,
            labels: None,
        });
    }
    Err(PyValueError::new_err(
        "y must be a 1-D numeric array or a sequence of string labels",
    ))
}

/// Encode an outcome with the label order of a fitted model.
pub(crate) fn encode_like(
    y: &Bound<'_, PyAny>,
    labels: &Option<Vec<String>>,
) -> PyResult<Vec<f64>> {
    Ok(decode_outcome(y, labels.clone())?.values)
}

/// Labels of the fitted levels (the string label of each code, or the
/// numeric value formatted).
pub(crate) fn level_labels(levels: &[f64], labels: &Option<Vec<String>>) -> Vec<String> {
    levels
        .iter()
        .map(|&l| match labels {
            Some(lab) => lab.get(l as usize).cloned().unwrap_or_else(|| fmt_level(l)),
            None => fmt_level(l),
        })
        .collect()
}

/// Dense 0-based codes of arbitrary group / stratum labels (ints or
/// strings), in order of first appearance.
pub(crate) fn py_label_codes(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    fn recode<T: Ord + Clone>(labels: &[T]) -> Vec<usize> {
        let mut map = std::collections::BTreeMap::new();
        labels
            .iter()
            .map(|l| {
                let next = map.len();
                *map.entry(l.clone()).or_insert(next)
            })
            .collect()
    }
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        return Ok(recode(&v));
    }
    if let Ok(v) = obj.extract::<Vec<String>>() {
        return Ok(recode(&v));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a sequence of integer or string labels"
    )))
}

pub(crate) fn opt_weights(
    w: Option<PyReadonlyArray1<'_, f64>>,
    n: usize,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    match w {
        None => Ok(None),
        Some(a) => {
            let v = a.as_array().to_vec();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "{name} has {} entries but x has {n} rows",
                    v.len()
                )));
            }
            Ok(Some(v))
        }
    }
}

pub(crate) fn check_rows(model: &str, x: &Mat<f64>, n_y: usize) -> PyResult<()> {
    if x.nrows() == 0 || n_y == 0 {
        return Err(crate::pymodels::errors::empty_input_err(model));
    }
    if x.nrows() != n_y {
        return Err(crate::pymodels::errors::x_y_row_mismatch_err(
            model,
            x.nrows(),
            n_y,
        ));
    }
    Ok(())
}

pub(crate) fn check_cols(x: &Mat<f64>, p: usize) -> PyResult<()> {
    if x.ncols() != p {
        return Err(PyValueError::new_err(format!(
            "x has {} columns but the model has {p}",
            x.ncols()
        )));
    }
    Ok(())
}

// ============================================================================
// Ordinal
// ============================================================================

/// Cumulative link model for an ordered outcome, as ``rms::orm`` /
/// ``rms::lrm`` / ``MASS::polr``.
///
/// For ordered levels ``y_1 < ... < y_k`` the model is
/// ``P(Y >= y_{j+1} | x) = F(alpha_j + x @ beta)``, ``j = 1..k-1``, with
/// decreasing intercepts ``alpha_j`` (``intercepts``) and the link ``F``. The
/// logistic link is the proportional odds model. A continuous outcome (one
/// intercept per distinct value) gives ``orm``'s semiparametric regression.
///
/// **Sign convention.** ``intercepts`` and ``coefficients`` follow
/// ``rms::orm``: a positive coefficient moves the distribution towards higher
/// levels. ``MASS::polr`` writes ``P(Y <= y_j | x) = F(zeta_j - x @ beta)``:
/// the same ``coefficients`` and ``zeta_j = -alpha_j`` (``thresholds``).
///
/// Parameters
/// ----------
/// link : {"logistic", "probit", "loglog", "cloglog", "cauchit"}, default "logistic"
///     The link (``orm``'s ``family``).
/// penalty : float, default 0.0
///     Ridge penalty ``penalty/2 * sum(beta**2)`` on the slopes
///     (``orm(penalty=)``); the covariance is then the penalized one
///     (``var.penalty = "simple"``, see ``vcov_sandwich``).
/// max_iter : int, default 100
///     Maximum Newton iterations.
/// tol : float, default 1e-10
///     Convergence tolerance of the score.
/// confidence_level : float, default 0.95
///     Level of the coefficient and prediction intervals.
///
/// Notes
/// -----
/// ``y`` passed to ``fit`` may be numeric (its sorted distinct values are the
/// levels) or string labels (sorted lexicographically, or in the order given
/// by ``levels=``; the fitted ``levels`` are then the codes ``0..k-1`` and
/// ``labels`` the strings). Validated against R ``rms::orm`` / ``lrm``
/// (all five links, weights, offsets, ``Mean``/``Quantile.orm``,
/// ``robcov``), ``MASS::polr`` and the proportional-odds score test on the
/// ``anofox-regression`` 0.12.2 reference fixtures.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from polars_statistics import Ordinal
/// >>>
/// >>> model = Ordinal(link="logistic").fit(x, y)
/// >>> model.coefficients, model.thresholds
/// >>> model.predict_proba(x[:3])
#[pyclass(name = "Ordinal")]
pub struct PyOrdinal {
    link: OrdinalLink,
    penalty: f64,
    max_iter: usize,
    tol: f64,
    confidence_level: f64,
    labels: Option<Vec<String>>,
    data: Option<(Mat<f64>, Col<f64>)>,
    fitted: Option<FittedOrdinal>,
}

impl PyOrdinal {
    fn fit_ref(&self) -> PyResult<&FittedOrdinal> {
        self.fitted
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ordinal"))
    }

    fn data_ref(&self) -> PyResult<&(Mat<f64>, Col<f64>)> {
        self.data
            .as_ref()
            .ok_or_else(|| crate::pymodels::errors::not_fitted_err("Ordinal"))
    }

    fn x_new(&self, x: PyReadonlyArray2<'_, f64>) -> PyResult<Mat<f64>> {
        let xm = x.to_faer();
        check_cols(&xm, self.fit_ref()?.coefficients().nrows())?;
        Ok(xm)
    }

    /// The dense covariance of `(α, β)`; refused beyond
    /// `DENSE_VCOV_MAX_INTERCEPTS` intercepts (it is `(k − 1 + p)²`).
    fn dense_vcov(&self) -> PyResult<Mat<f64>> {
        let f = self.fit_ref()?;
        let m = f.intercepts().nrows();
        if m > DENSE_VCOV_MAX_INTERCEPTS {
            return Err(PyValueError::new_err(format!(
                "the full covariance has {m} intercepts (more than {DENSE_VCOV_MAX_INTERCEPTS}, \
                 e.g. a continuous outcome); use vcov_slopes / std_errors"
            )));
        }
        Ok(f.vcov())
    }

    /// Standard errors of `(α, β)` from the model-based covariance.
    fn all_se(&self) -> PyResult<Vec<f64>> {
        let v = self.dense_vcov()?;
        Ok((0..v.nrows()).map(|j| v[(j, j)].sqrt()).collect())
    }
}

#[pymethods]
impl PyOrdinal {
    #[new]
    #[pyo3(signature = (
        link="logistic",
        penalty=0.0,
        max_iter=100,
        tol=1e-10,
        confidence_level=0.95
    ))]
    fn new(
        link: &str,
        penalty: f64,
        max_iter: usize,
        tol: f64,
        confidence_level: f64,
    ) -> PyResult<Self> {
        let link = parse_ordinal_link(link).map_err(PyValueError::new_err)?;
        if penalty.is_nan() || penalty < 0.0 {
            return Err(PyValueError::new_err(format!(
                "penalty must be >= 0, got {penalty}"
            )));
        }
        if max_iter < 1 {
            return Err(PyValueError::new_err(format!(
                "max_iter must be >= 1, got {max_iter}"
            )));
        }
        if tol.is_nan() || tol <= 0.0 {
            return Err(PyValueError::new_err(format!("tol must be > 0, got {tol}")));
        }
        check_level("confidence_level", confidence_level)?;
        Ok(Self {
            link,
            penalty,
            max_iter,
            tol,
            confidence_level,
            labels: None,
            data: None,
            fitted: None,
        })
    }

    /// Fit the model.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n_samples, n_features)
    ///     Predictors (no intercept column; the intercepts are the cut-points).
    ///     May have zero columns (intercept-only model).
    /// y : array-like of shape (n_samples,)
    ///     Ordered outcome: numeric values, or string labels.
    /// weights : array-like, optional
    ///     Case weights.
    /// offset : array-like, optional
    ///     Offset added to the linear predictor.
    /// levels : list of str, optional
    ///     Order of string labels (lowest first); default sorted.
    ///
    /// Returns
    /// -------
    /// Ordinal
    ///     The fitted model (``self``).
    #[pyo3(signature = (x, y, weights=None, offset=None, levels=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        x: PyReadonlyArray2<'py, f64>,
        y: &Bound<'py, PyAny>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        offset: Option<PyReadonlyArray1<'py, f64>>,
        levels: Option<Vec<String>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let yd = decode_outcome(y, levels)?;
        let xm = x.to_faer();
        check_rows("Ordinal", &xm, yd.values.len())?;
        let n = xm.nrows();
        let mut b = OrdinalRegressor::builder()
            .link(slf.link)
            .max_iterations(slf.max_iter)
            .tolerance(slf.tol);
        if slf.penalty > 0.0 {
            b = b.penalty(slf.penalty);
        }
        if let Some(w) = opt_weights(weights, n, "weights")? {
            b = b.weights(Col::from_fn(n, |i| w[i]));
        }
        if let Some(o) = opt_weights(offset, n, "offset")? {
            b = b.offset(Col::from_fn(n, |i| o[i]));
        }
        let yc = Col::from_fn(n, |i| yd.values[i]);
        let fit = b
            .build()
            .fit(&xm, &yc)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        slf.fitted = Some(fit);
        slf.labels = yd.labels;
        slf.data = Some((xm, yc));
        Ok(slf)
    }

    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// The link name.
    #[getter]
    fn link(&self) -> String {
        ordinal_link_name(self.link).to_string()
    }

    /// The distinct outcome values ``y_1 < ... < y_k`` (codes ``0..k-1`` for a
    /// string outcome).
    #[getter]
    fn levels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, self.fit_ref()?.levels()))
    }

    /// The label of each level (the string labels, or the formatted values).
    #[getter]
    fn labels(&self) -> PyResult<Vec<String>> {
        Ok(level_labels(self.fit_ref()?.levels(), &self.labels))
    }

    /// Total weight of each level.
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, self.fit_ref()?.counts()))
    }

    /// Intercepts ``alpha_j`` of ``P(Y >= y_{j+1})`` (``rms::orm``; decreasing).
    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.intercepts())))
    }

    /// ``MASS::polr`` thresholds ``zeta_j = -alpha_j`` (increasing).
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<f64> = self.fit_ref()?.intercepts().iter().map(|a| -a).collect();
        Ok(arr(py, &v))
    }

    /// Standard errors of the intercepts.
    #[getter]
    fn intercept_std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = self.fit_ref()?.intercepts().nrows();
        Ok(arr(py, &self.all_se()?[..m]))
    }

    /// Slopes ``beta``.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(self.fit_ref()?.coefficients())))
    }

    /// Standard errors of the slopes.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.std_errors())))
    }

    /// Wald z statistics of the slopes.
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.z_values())))
    }

    /// Two-sided p-values of the slopes' Wald z statistics.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.p_values())))
    }

    /// Lower Wald confidence limits of the slopes.
    #[getter]
    fn conf_interval_lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let f = self.fit_ref()?;
        let z = normal_crit(self.confidence_level);
        let v: Vec<f64> = f
            .coefficients()
            .iter()
            .zip(f.std_errors().iter())
            .map(|(b, s)| b - z * s)
            .collect();
        Ok(arr(py, &v))
    }

    /// Upper Wald confidence limits of the slopes.
    #[getter]
    fn conf_interval_upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let f = self.fit_ref()?;
        let z = normal_crit(self.confidence_level);
        let v: Vec<f64> = f
            .coefficients()
            .iter()
            .zip(f.std_errors().iter())
            .map(|(b, s)| b + z * s)
            .collect();
        Ok(arr(py, &v))
    }

    /// Log-likelihood at the estimate (unpenalized).
    #[getter]
    fn log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.log_likelihood())
    }

    /// Log-likelihood of the intercept-only model (with the offset).
    #[getter]
    fn null_log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.null_log_likelihood())
    }

    /// The maximised penalized objective ``loglik - penalty/2 * sum(beta**2)``.
    #[getter]
    fn penalized_log_likelihood(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.penalized_log_likelihood())
    }

    /// Model likelihood-ratio chi-square against the intercept-only model.
    #[getter]
    fn lr_chisq(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.lr_chisq())
    }

    /// Number of slopes.
    #[getter]
    fn lr_df(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.lr_df())
    }

    /// Effective degrees of freedom of the slopes (``lr_df`` without a
    /// penalty); the d.f. of ``lr_p_value``.
    #[getter]
    fn effective_df(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.effective_df())
    }

    /// Per-slope effective degrees of freedom (``orm``'s
    /// ``effective.df.diagonal`` without the intercepts).
    #[getter]
    fn effective_df_diagonal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(arr(py, &col_vec(&self.fit_ref()?.effective_df_diagonal())))
    }

    /// p-value of the likelihood-ratio test on ``effective_df`` d.f.
    #[getter]
    fn lr_p_value(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.lr_p_value())
    }

    /// AIC ``-2 loglik + 2 (k - 1 + effective_df)``.
    #[getter]
    fn aic(&self) -> PyResult<f64> {
        Ok(self.fit_ref()?.aic())
    }

    /// Number of observations.
    #[getter]
    fn n_observations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.n_observations())
    }

    /// Newton iterations used.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.fit_ref()?.iterations())
    }

    /// Whether the score reached the tolerance.
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fit_ref()?.converged())
    }

    /// Full covariance of ``(intercepts, coefficients)``, intercepts first
    /// (penalized for a penalized fit). Dense ``(k - 1 + p)^2``: raises for
    /// more than 5000 intercepts (use ``vcov_slopes``).
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok((&self.dense_vcov()?).into_numpy(py))
    }

    /// Covariance of the slopes only.
    #[getter]
    fn vcov_slopes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok((&self.fit_ref()?.vcov_slopes()).into_numpy(py))
    }

    /// Sandwich covariance of a penalized fit (``var.penalty = "sandwich"``);
    /// equal to ``vcov`` without a penalty.
    fn vcov_sandwich<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok((&self.fit_ref()?.vcov_sandwich()).into_numpy(py))
    }

    /// Per-observation score contributions ``(n, k - 1 + p)``, intercepts
    /// first, at the estimate.
    fn score_contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (x, y) = self.data_ref()?;
        let u = self
            .fit_ref()?
            .score_contributions(x, y)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((&u).into_numpy(py))
    }

    /// Cluster-robust covariance of ``(intercepts, coefficients)``.
    ///
    /// Parameters
    /// ----------
    /// clusters : array-like of int, shape (n_samples,) or (n_samples, d)
    ///     Cluster labels of the fitted rows (2-D for multi-way clustering).
    /// type : {"robcov", "hc0", "hc1", "hc2", "hc3"}, default "robcov"
    ///     ``"robcov"`` is ``rms::robcov(fit, cluster)`` exactly; the others
    ///     use the generic cluster sandwich with that small-sample kind.
    /// cadjust : bool, default True
    ///     ``G/(G-1)`` cluster adjustment (ignored for ``"robcov"``).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    #[pyo3(signature = (clusters, r#type="robcov", cadjust=true))]
    fn cluster_vcov<'py>(
        &self,
        py: Python<'py>,
        clusters: &Bound<'py, PyAny>,
        r#type: &str,
        cadjust: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (x, y) = self.data_ref()?;
        let codes = crate::pymodels::surface::cluster_codes(clusters)?;
        crate::pymodels::surface::check_cluster_rows(&codes, x.nrows())?;
        let options = if r#type.eq_ignore_ascii_case("robcov") {
            ClusterOptions::robcov()
        } else {
            crate::pymodels::surface::cluster_options(r#type, cadjust)?
        };
        let refs: Vec<&[usize]> = codes.iter().map(Vec::as_slice).collect();
        let v = self
            .fit_ref()?
            .cluster_vcov(x, y, &refs, &options)
            .map_err(|e| PyValueError::new_err(format!("cluster_vcov: {e}")))?;
        Ok((&v).into_numpy(py))
    }

    /// Linear predictor ``x @ beta`` (no intercept, no offset).
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = self.x_new(x)?;
        Ok(arr(py, &col_vec(&self.fit_ref()?.linear_predictor(&xm))))
    }

    /// Exceedance probabilities ``P(Y >= y_{j+1} | x)``, shape ``(n, k - 1)``.
    fn predict_exceedance<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.exceedance_probabilities(&xm)).into_numpy(py))
    }

    /// Category probabilities ``P(Y = y_j | x)``, shape ``(n, k)``, columns in
    /// ``levels`` order.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = self.x_new(x)?;
        Ok((&self.fit_ref()?.category_probabilities(&xm)).into_numpy(py))
    }

    /// The most probable level of each row (a value of ``levels``; map codes
    /// to ``labels`` for a string outcome).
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

    /// Predicted mean ``sum_j y_j P(Y = y_j | x)`` (``rms::Mean.orm``).
    fn predict_mean<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = self.x_new(x)?;
        Ok(arr(py, &col_vec(&self.fit_ref()?.predict_mean(&xm))))
    }

    /// Predicted mean and its delta-method standard error (``Mean.orm`` with
    /// ``conf.int``).
    ///
    /// Returns
    /// -------
    /// tuple of numpy.ndarray
    ///     ``(mean, se)``.
    #[allow(clippy::type_complexity)]
    fn predict_mean_with_se<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let xm = self.x_new(x)?;
        let (m, se) = self.fit_ref()?.predict_mean_with_se(&xm);
        Ok((arr(py, &col_vec(&m)), arr(py, &col_vec(&se))))
    }

    /// Predicted ``q``-quantile of ``Y`` (``rms::Quantile.orm``).
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n, n_features)
    /// q : float, default 0.5
    ///     Quantile level in (0, 1).
    /// method : {"interpolated", "discrete"}, default "interpolated"
    ///     Linear interpolation between levels (rms default) or the smallest
    ///     level whose CDF reaches ``q``.
    #[pyo3(signature = (x, q=0.5, method="interpolated"))]
    fn predict_quantile<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        q: f64,
        method: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        check_level("q", q)?;
        let m = parse_ordinal_quantile_method(method).map_err(PyValueError::new_err)?;
        let xm = self.x_new(x)?;
        Ok(arr(
            py,
            &col_vec(&self.fit_ref()?.predict_quantile(&xm, q, m)),
        ))
    }

    /// Predicted ``q``-quantile with pointwise confidence limits
    /// (``Quantile.orm(conf.int=)``).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``estimate``, ``lower``, ``upper``.
    #[pyo3(signature = (x, q=0.5, method="interpolated", confidence_level=None))]
    fn predict_quantile_ci<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        q: f64,
        method: &str,
        confidence_level: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        check_level("q", q)?;
        let level = confidence_level.unwrap_or(self.confidence_level);
        check_level("confidence_level", level)?;
        let m = parse_ordinal_quantile_method(method).map_err(PyValueError::new_err)?;
        let xm = self.x_new(x)?;
        let (e, lo, hi) = self.fit_ref()?.predict_quantile_ci(&xm, q, m, level);
        let d = PyDict::new(py);
        d.set_item("estimate", arr(py, &col_vec(&e)))?;
        d.set_item("lower", arr(py, &col_vec(&lo)))?;
        d.set_item("upper", arr(py, &col_vec(&hi)))?;
        Ok(d)
    }

    /// Score test of proportional odds (parallel slopes, RMS §13.3) on the
    /// fitted data.
    ///
    /// Parameters
    /// ----------
    /// columns : list of int, optional
    ///     0-based predictor columns tested (all when None).
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``statistic``, ``df`` (``len(columns) * (k - 2)``) and ``p_value``.
    #[pyo3(signature = (columns=None))]
    fn proportional_odds_test<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (x, y) = self.data_ref()?;
        let cols = columns.unwrap_or_default();
        let t = self
            .fit_ref()?
            .proportional_odds_score_test(x, y, &cols)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("statistic", t.statistic)?;
        d.set_item("df", t.df)?;
        d.set_item("p_value", t.p_value)?;
        Ok(d)
    }

    /// Observed vs model-expected means of one predictor within each outcome
    /// level (``rms::plot.xmean.ordinaly``), a graphical check of the
    /// proportional-odds (and continuation-ratio) assumption.
    ///
    /// Parameters
    /// ----------
    /// x : array-like of shape (n,)
    ///     One predictor.
    /// y : array-like of shape (n,)
    ///     Numeric ordered outcome.
    /// cr : bool, default True
    ///     Also compute the continuation-ratio expectation.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``levels``, ``observed``, ``expected_po`` and ``expected_cr``
    ///     (``None`` without ``cr``).
    #[staticmethod]
    #[pyo3(signature = (x, y, cr=true))]
    fn xmean_ordinaly<'py>(
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        cr: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xc: Col<f64> = x.to_faer();
        let yc: Col<f64> = y.to_faer();
        let r = xmean_ordinaly(&xc, &yc, cr).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("levels", arr(py, &r.levels))?;
        d.set_item("observed", arr(py, &r.observed))?;
        d.set_item("expected_po", arr(py, &r.expected_po))?;
        d.set_item("expected_cr", r.expected_cr.as_ref().map(|v| arr(py, v)))?;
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
