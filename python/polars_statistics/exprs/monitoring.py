"""Model monitoring against a fitted reference.

Wraps the ``classification`` calibrators, ``multivariate`` PCA and ``monitoring``
module of anofox-statistics 0.10.1 (NannyML 0.13.1's CBPE,
``DataReconstructionDriftCalculator`` and thresholds; validated against NannyML,
scikit-learn and R ``prcomp``).

A model is fitted once on reference data by a class (:class:`IsotonicCalibrator`,
:class:`PlattCalibrator`, :class:`PCA`, :class:`ReconstructionDrift`, :class:`CBPE`).
The expressions below take that fitted model through ``model=`` and carry its fitted
state (a handful of numbers) into the plugin, so one reference serves every group::

    cbpe = ps.CBPE().fit(ref["score"], ref["label"])
    analysis.group_by("chunk").agg(ps.cbpe_estimate("score", model=cbpe))

``model=`` also accepts the model's ``to_dict()`` output, so a persisted model works
without refitting.

* Per row: :func:`calibrate`, :func:`pca_transform`, :func:`pca_reconstruct`,
  :func:`pca_reconstruction_error`, :func:`reconstruction_row_errors`.
* Per chunk (aggregations): :func:`reconstruction_error`, :func:`cbpe_estimate`,
  :func:`realized_performance`, :func:`threshold_band`.
* Helper: :func:`threshold_alert` (pure Polars).

Matrices (PCA, reconstruction) are given as a list of numeric columns or as one
``List(f64)`` / ``Array(f64, d)`` column. Data that leaves a result undefined (an empty
chunk, a non-finite value) gives NaN or null rather than an error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Union

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

Columns = Union[str, pl.Expr, Sequence[Union[str, pl.Expr]]]
ThresholdMethod = Literal["std", "constant", "relative"]

#: The ten CBPE / realized-performance metrics, in output order.
CBPE_METRICS = (
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
)


def _col(x: pl.Expr | str) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def _columns(columns: Columns) -> list[pl.Expr]:
    """One expression per matrix column (or a single List / Array column)."""
    if isinstance(columns, (str, pl.Expr)):
        return [_col(columns)]
    cols = [_col(c) for c in columns]
    if not cols:
        raise ValueError("columns must not be empty")
    return cols


def _plugin(
    name: str, args: list[pl.Expr], kwargs: dict[str, Any], *, elementwise: bool
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=args,
        kwargs=kwargs or None,
        returns_scalar=not elementwise,
        is_elementwise=elementwise,
    )


def _plain(v: Any) -> Any:
    """numpy arrays / scalars to plain Python lists / floats (picklable kwargs)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, Mapping):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _state(model: Any, what: str) -> dict[str, Any]:
    """The fitted state of ``model`` (a fitted class instance or its ``to_dict()``)."""
    if isinstance(model, Mapping):
        d = dict(model)
    elif hasattr(model, "to_dict"):
        d = model.to_dict()
    else:
        raise TypeError(f"model must be a fitted {what} or its to_dict(), got {type(model)!r}")
    if d.get("fitted") is False:
        raise ValueError(f"model is not fitted: call {what}.fit(...) first")
    return {k: _plain(v) for k, v in d.items()}


def _need(d: Mapping[str, Any], keys: Sequence[str], what: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError(f"model is not a fitted {what}: missing {missing}")


_PCA_KEYS = ("center", "sdev", "rotation", "explained_variance_ratio")


def _pca_kwargs(model: Any, what: str) -> dict[str, Any]:
    d = _state(model, what)
    _need(d, _PCA_KEYS, what)
    return {k: d.get(k) for k in (*_PCA_KEYS, "scale")}


def _check_components(n_components: int | None) -> int | None:
    if n_components is None:
        return None
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
        raise ValueError(f"n_components must be a positive integer, got {n_components!r}")
    return n_components


# =============================================================================
# calibrate
# =============================================================================


def calibrate(scores: pl.Expr | str, model: Any) -> pl.Expr:
    """
    Calibrated probabilities of classifier scores, per row.

    Applies a fitted :class:`IsotonicCalibrator` (linear interpolation between the
    knots, clipped to the end knots, as scikit-learn's ``IsotonicRegression``), a
    fitted :class:`PlattCalibrator` (``1 / (1 + exp(a * score + b))``) or the
    calibrator of a fitted :class:`CBPE`.

    Parameters
    ----------
    scores : pl.Expr or str
        Classifier scores.
    model
        A fitted ``IsotonicCalibrator``, ``PlattCalibrator`` or ``CBPE``, or its
        ``to_dict()``.

    Returns
    -------
    pl.Expr
        Float64, one value per row (null for a null score).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> cal = ps.IsotonicCalibrator().fit([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    >>> pl.DataFrame({"s": [0.2, 0.9]}).with_columns(p=ps.calibrate("s", model=cal))
    """
    d = _state(model, "calibrator")
    if "kind" in d:
        kind = d["kind"]
        kw = {"kind": kind, "x": d.get("x") or [], "y": d.get("y") or []}
        kw.update({"a": d.get("a") or 0.0, "b": d.get("b") or 0.0})
    elif "calibration" in d:
        kind = d["calibration"]
        kw = {
            "kind": kind,
            "x": d.get("isotonic_x") or [],
            "y": d.get("isotonic_y") or [],
            "a": d.get("platt_a") or 0.0,
            "b": d.get("platt_b") or 0.0,
        }
    else:
        raise ValueError("model is not a fitted IsotonicCalibrator, PlattCalibrator or CBPE")
    return _plugin("pl_calibrate", [_col(scores).cast(pl.Float64)], kw, elementwise=True)


# =============================================================================
# PCA
# =============================================================================


def _pca_expr(name: str, columns: Columns, model: Any, n_components: int | None) -> pl.Expr:
    kw = _pca_kwargs(model, "PCA")
    kw["n_components"] = _check_components(n_components)
    return _plugin(name, _columns(columns), kw, elementwise=True)


def pca_transform(columns: Columns, model: Any, n_components: int | None = None) -> pl.Expr:
    """
    Principal component scores of each row, from a fitted :class:`PCA`.

    ``((x - center) / scale) @ rotation[:, :k]``, R ``predict(prcomp(...))``.

    Parameters
    ----------
    columns : str, pl.Expr or sequence of them
        The feature columns in the order the PCA was fitted on, or one
        ``List(f64)`` / ``Array(f64, d)`` column.
    model
        A fitted ``PCA`` (or ``ReconstructionDrift``), or its ``to_dict()``.
    n_components : int, optional
        Leading components to return (default: all).

    Returns
    -------
    pl.Expr
        ``List(Float64)`` of ``k`` scores per row; null for a row with a missing or
        non-finite value.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), schema=["a", "b", "c"])
    >>> pca = ps.PCA().fit(df.to_numpy())
    >>> df.select(pc=ps.pca_transform(["a", "b", "c"], model=pca, n_components=2))
    """
    return _pca_expr("pl_pca_transform", columns, model, n_components)


def pca_reconstruct(columns: Columns, model: Any, n_components: int | None = None) -> pl.Expr:
    """
    Each row rebuilt from its first ``n_components`` principal components.

    Parameters
    ----------
    columns, model, n_components
        As in :func:`pca_transform`.

    Returns
    -------
    pl.Expr
        ``List(Float64)`` of ``d`` values per row, on the original scale.
    """
    return _pca_expr("pl_pca_reconstruct", columns, model, n_components)


def pca_reconstruction_error(
    columns: Columns, model: Any, n_components: int | None = None
) -> pl.Expr:
    """
    Reconstruction error of each row: the Euclidean distance between the standardised
    row and its reconstruction from ``n_components`` components.

    Parameters
    ----------
    columns, model, n_components
        As in :func:`pca_transform`.

    Returns
    -------
    pl.Expr
        Float64 per row; null for a row with a missing or non-finite value.
    """
    return _pca_expr("pl_pca_reconstruction_error", columns, model, n_components)


# =============================================================================
# Reconstruction drift
# =============================================================================


def _reconstruction_kwargs(model: Any) -> dict[str, Any]:
    kw = _pca_kwargs(model, "ReconstructionDrift")
    d = _state(model, "ReconstructionDrift")
    _need(d, ("n_components", "impute_nan"), "ReconstructionDrift")
    kw["n_components"] = int(d["n_components"])
    kw["impute_nan"] = bool(d["impute_nan"])
    return kw


def reconstruction_error(columns: Columns, model: Any) -> pl.Expr:
    """
    Multivariate drift of one chunk: its mean PCA reconstruction error.

    NannyML's ``DataReconstructionDriftCalculator`` per chunk, against the reference
    a :class:`ReconstructionDrift` was fitted on. Use it in ``group_by("chunk").agg``;
    alert bands come from the reference chunks with :func:`threshold_band` (or
    ``ReconstructionDrift.thresholds``).

    Parameters
    ----------
    columns : str, pl.Expr or sequence of them
        The feature columns in the fitted order, or one ``List(f64)`` /
        ``Array(f64, d)`` column. Missing values are imputed with the reference means
        (``impute_nan=True``); null list rows are dropped.
    model
        A fitted ``ReconstructionDrift``, or its ``to_dict()``.

    Returns
    -------
    pl.Expr
        Struct{n: u32, value: f64, std: f64, sampling_error: f64,
        lower_confidence: f64, upper_confidence: f64}: the mean row error, the sample
        standard deviation of the row errors, ``std / sqrt(n)`` and
        ``value -/+ 3 sampling_error`` (lower bound clipped at 0). An empty chunk gives
        NaN and a null ``n``.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> rng = np.random.default_rng(0)
    >>> ref = pl.DataFrame(rng.normal(size=(200, 3)), schema=["a", "b", "c"])
    >>> drift = ps.ReconstructionDrift().fit(ref.to_numpy())
    >>> cur = ref.with_row_index().with_columns(chunk=pl.col("index") // 50)
    >>> cur.group_by("chunk").agg(e=ps.reconstruction_error(["a", "b", "c"], model=drift))
    """
    return _plugin(
        "pl_reconstruction_error",
        _columns(columns),
        _reconstruction_kwargs(model),
        elementwise=False,
    )


def reconstruction_row_errors(columns: Columns, model: Any) -> pl.Expr:
    """
    PCA reconstruction error of each row, against a fitted :class:`ReconstructionDrift`.

    Parameters
    ----------
    columns, model
        As in :func:`reconstruction_error`.

    Returns
    -------
    pl.Expr
        Float64 per row after imputation; null for a null list row or a row the model
        cannot score.
    """
    return _plugin(
        "pl_reconstruction_row_errors",
        _columns(columns),
        _reconstruction_kwargs(model),
        elementwise=True,
    )


# =============================================================================
# threshold_band / threshold_alert
# =============================================================================


def _opt_float(name: str, v: float | None) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number or None, got {v!r}")
    return float(v)


def threshold_band(
    values: pl.Expr | str,
    method: ThresholdMethod = "std",
    lower: float | None = 3.0,
    upper: float | None = 3.0,
    *,
    clamp_lower: float | None = None,
    clamp_upper: float | None = None,
    override_with_none: bool = False,
) -> pl.Expr:
    """
    Alert thresholds from reference values (NannyML's thresholds).

    Parameters
    ----------
    values : pl.Expr or str
        Reference values, typically one metric value per reference chunk. Nulls are
        dropped and NaN ignored.
    method : {"std", "constant", "relative"}, default "std"
        ``"std"``: mean -/+ ``lower`` / ``upper`` population standard deviations
        (NannyML's ``StandardDeviationThreshold``, default 3 and 3).
        ``"constant"``: ``lower`` and ``upper`` are the bounds.
        ``"relative"``: mean -/+ ``lower`` / ``upper`` times ``|mean|``.
    lower, upper : float or None, default 3.0
        Multipliers, bounds or shares; ``None`` gives no bound on that side.
    clamp_lower, clamp_upper : float, optional
        Value limits of the metric (e.g. 0 and 1 for a rate). A bound beyond its limit
        is replaced by the limit.
    override_with_none : bool, default False
        Replace a bound beyond its limit by null instead of the limit.

    Returns
    -------
    pl.Expr
        Struct{lower: f64, upper: f64}; a missing bound is null. No usable reference
        values give nulls.

    Raises
    ------
    ValueError
        An unknown method, a negative multiplier, or constant bounds with
        ``lower >= upper``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> ref = pl.DataFrame({"auc": [0.91, 0.93, 0.92, 0.95, 0.90]})
    >>> ref.select(ps.threshold_band("auc", clamp_lower=0.0, clamp_upper=1.0).alias("b"))
    """
    if method not in ("std", "constant", "relative"):
        raise ValueError(f"method must be 'std', 'constant' or 'relative', got {method!r}")
    lo, up = _opt_float("lower", lower), _opt_float("upper", upper)
    if method != "constant":
        for name, v in (("lower", lo), ("upper", up)):
            if v is not None and v < 0:
                raise ValueError(f"{name} must be non-negative for method {method!r}, got {v}")
    elif lo is not None and up is not None and lo >= up:
        raise ValueError(f"lower ({lo}) must be less than upper ({up})")
    kw = {
        "method": method,
        "lower": lo,
        "upper": up,
        "clamp_lower": _opt_float("clamp_lower", clamp_lower),
        "clamp_upper": _opt_float("clamp_upper", clamp_upper),
        "override_with_none": bool(override_with_none),
    }
    return _plugin("pl_threshold_band", [_col(values).cast(pl.Float64)], kw, elementwise=False)


def threshold_alert(
    value: pl.Expr | str,
    lower: pl.Expr | str | float | None = None,
    upper: pl.Expr | str | float | None = None,
) -> pl.Expr:
    """
    Whether a value lies outside a threshold band (pure Polars).

    ``value < lower`` or ``value > upper``; a null bound never alerts, and a null or NaN
    value does not alert (NannyML's ``alert``).

    Parameters
    ----------
    value : pl.Expr or str
        The monitored value, e.g. ``roc_auc_value`` of :func:`cbpe_estimate`.
    lower, upper : pl.Expr, str or float, optional
        The bounds, e.g. ``pl.col("band").struct.field("lower")``.

    Returns
    -------
    pl.Expr
        Boolean.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"v": [0.5, 0.95, 1.2]})
    >>> df.select(ps.threshold_alert("v", lower=0.8, upper=1.0))
    """

    def bound(b: pl.Expr | str | float | None) -> pl.Expr | None:
        if b is None:
            return None
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            return pl.lit(float(b))
        return _col(b)  # type: ignore[arg-type]

    v = _col(value).cast(pl.Float64)
    out = pl.lit(False)
    lo, up = bound(lower), bound(upper)
    if lo is not None:
        out = out | (v < lo).fill_null(False)
    if up is not None:
        out = out | (v > up).fill_null(False)
    return out.alias("alert")


# =============================================================================
# CBPE / realized performance
# =============================================================================


def _flag(x: pl.Expr | str) -> pl.Expr:
    return _col(x).cast(pl.Boolean)


def cbpe_estimate(
    scores: pl.Expr | str,
    model: Any,
    predictions: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Estimated performance of one unlabelled chunk (NannyML's CBPE).

    The expected confusion matrix of the chunk from the scores calibrated on the
    reference a :class:`CBPE` was fitted on, and from it ROC AUC, F1, precision, recall,
    specificity, accuracy and the four confusion counts, each with a sampling error
    from the reference and a band ``value -/+ 3 sampling_error``. Use it in
    ``group_by("chunk").agg``.

    Parameters
    ----------
    scores : pl.Expr or str
        Model scores of the chunk. Rows with a null (or a NaN score) are dropped.
    model
        A fitted ``CBPE``, or its ``to_dict()``.
    predictions : pl.Expr or str, optional
        The model's predicted labels (bool or 0/1). Default: ``score >= threshold``.

    Returns
    -------
    pl.Expr
        Flat struct: ``n`` (u32) and, for each metric of :data:`CBPE_METRICS`,
        ``<metric>_value``, ``<metric>_sampling_error``, ``<metric>_lower_confidence``,
        ``<metric>_upper_confidence`` (f64; rates clipped to [0, 1]). An empty chunk
        gives NaN and a null ``n``.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> rng = np.random.default_rng(1)
    >>> y = rng.integers(0, 2, 600)
    >>> s = np.clip(0.35 * y + rng.uniform(0, 0.65, 600), 0, 1)
    >>> cbpe = ps.CBPE().fit(s[:300], y[:300])
    >>> ana = pl.DataFrame({"score": s[300:], "chunk": np.arange(300) // 100})
    >>> est = ana.group_by("chunk").agg(ps.cbpe_estimate("score", model=cbpe).alias("e"))
    >>> est.unnest("e").select("chunk", "roc_auc_value", "roc_auc_sampling_error")
    """
    d = _state(model, "CBPE")
    _need(d, ("calibration", "threshold", "sampling"), "CBPE")
    kw = {
        "calibration": d["calibration"],
        "isotonic_x": d.get("isotonic_x") or [],
        "isotonic_y": d.get("isotonic_y") or [],
        "platt_a": d.get("platt_a") or 0.0,
        "platt_b": d.get("platt_b") or 0.0,
        "threshold": float(d["threshold"]),
        "sampling": {k: float(v) for k, v in d["sampling"].items()},
        "has_predictions": predictions is not None,
    }
    args = [_col(scores).cast(pl.Float64)]
    if predictions is not None:
        args.append(_flag(predictions))
    return _plugin("pl_cbpe_estimate", args, kw, elementwise=False)


def realized_performance(
    scores: pl.Expr | str,
    labels: pl.Expr | str,
    predictions: pl.Expr | str | None = None,
    *,
    threshold: float = 0.5,
) -> pl.Expr:
    """
    Realized performance of one labelled chunk (the metrics CBPE estimates).

    Parameters
    ----------
    scores : pl.Expr or str
        Model scores (used for ROC AUC). Rows with a null (or a NaN score) are dropped.
    labels : pl.Expr or str
        True labels (bool or 0/1).
    predictions : pl.Expr or str, optional
        Predicted labels; default ``scores >= threshold``.
    threshold : float, default 0.5
        Decision threshold when ``predictions`` is not given.

    Returns
    -------
    pl.Expr
        Struct{n: u32, roc_auc, f1, precision, recall, specificity, accuracy,
        true_positive, false_positive, false_negative, true_negative: f64}. A metric
        that is undefined in the chunk (one class only) is NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"s": [0.9, 0.2, 0.7, 0.4], "y": [1, 0, 0, 1]})
    >>> df.select(ps.realized_performance("s", "y").alias("r")).unnest("r")
    """
    if isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    s = _col(scores).cast(pl.Float64)
    p = _flag(predictions) if predictions is not None else (s >= float(threshold))
    return _plugin("pl_realized_performance", [s, p, _flag(labels)], {}, elementwise=False)
