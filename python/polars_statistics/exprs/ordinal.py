"""Ordinal and multi-class outcome expressions: cumulative link models
(``ordinal*``), the continuation-ratio model (``continuation_ratio*``) and
multinomial logistic regression (``multinomial_logistic*``), backed by
``anofox_regression``'s ``OrdinalRegressor``, ``ContinuationRatioRegressor``
and ``MultinomialLogisticRegressor``.

Outcome encoding
----------------
The outcome may be numeric (its sorted distinct values are the ordered
levels), a ``pl.String`` column (coded in lexicographic order) or a
``pl.Enum`` column (ordered by the Enum's categories — the way to give string
levels a meaningful order). The fitted ``levels`` are the numeric values, or
the codes ``0..k-1`` for String / Enum outcomes; ``labels`` holds the original
strings. A ``pl.Categorical`` (non-Enum) outcome is ordered by its physical
codes, which follow first appearance, so cast it to ``pl.Enum`` first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_LINKS = ("logistic", "probit", "loglog", "cloglog", "cauchit")
_QMETHODS = ("interpolated", "discrete")


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _outcome_args(y: pl.Expr | str) -> list[pl.Expr]:
    e = _as_expr(y)
    return [e.to_physical(), e.cast(pl.String)]


def _check_level(name: str, value: float) -> None:
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be in (0, 1), got {value}")


def _call(function_name: str, args: list[pl.Expr], kwargs: dict, returns_scalar: bool) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        function_name=function_name,
        args=args,
        kwargs=kwargs,
        returns_scalar=returns_scalar,
    )


# ---------------------------------------------------------------------------
# Ordinal (cumulative link) models
# ---------------------------------------------------------------------------


def _ordinal_call(
    function_name: str,
    y: pl.Expr | str,
    x: tuple,
    weights: pl.Expr | str | None,
    offset: pl.Expr | str | None,
    cluster: pl.Expr | str | None,
    link: str,
    penalty: float,
    max_iter: int,
    tol: float,
    conf_level: float,
    returns_scalar: bool,
    **extra,
) -> pl.Expr:
    """Validate and build the call; args are
    ``[y_physical, y_label, weights?, offset?, cluster?, *x]``."""
    link = str(link).lower()
    if link not in _LINKS:
        raise ValueError(f"unknown link {link!r} (expected one of {', '.join(_LINKS)})")
    if not penalty >= 0.0:
        raise ValueError(f"penalty must be >= 0, got {penalty}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if not tol > 0.0:
        raise ValueError(f"tol must be > 0, got {tol}")
    _check_level("conf_level", conf_level)
    args = _outcome_args(y)
    kwargs = {
        "link": link,
        "penalty": float(penalty),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "conf_level": float(conf_level),
    }
    for key, col, numeric in (
        ("has_weights", weights, True),
        ("has_offset", offset, True),
        ("has_cluster", cluster, False),
    ):
        kwargs[key] = col is not None
        if col is not None:
            e = _as_expr(col)
            args.append(e.cast(pl.Float64) if numeric else e)
    args.extend(_as_expr(xi).cast(pl.Float64) for xi in x)
    kwargs.update(extra)
    return _call(function_name, args, kwargs, returns_scalar)


def ordinal(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    cluster: pl.Expr | str | None = None,
    link: Literal["logistic", "probit", "loglog", "cloglog", "cauchit"] = "logistic",
    penalty: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> pl.Expr:
    """Cumulative link model for an ordered outcome, as ``rms::orm`` / ``MASS::polr``.

    ``P(Y >= y_{j+1} | x) = F(alpha_j + x'beta)`` with decreasing intercepts
    ``alpha_j`` and the link ``F``; the logistic link is the proportional odds
    model. A continuous outcome (one intercept per distinct value) gives
    ``orm``'s semiparametric regression. Works with ``group_by`` and
    ``.over``.

    **Sign convention:** ``intercepts`` / ``coefficients`` follow
    ``rms::orm`` (a positive coefficient shifts the distribution towards
    higher levels). ``MASS::polr`` has the same coefficients and thresholds
    ``zeta_j = -alpha_j`` (``thresholds``).

    Parameters
    ----------
    y : pl.Expr or str
        Ordered outcome: numeric, ``pl.String`` (lexicographic order) or
        ``pl.Enum`` (category order). See the module docs.
    *x : pl.Expr or str
        Predictors (none for an intercept-only model; no intercept column —
        the intercepts are the cut-points).
    weights : pl.Expr or str, optional
        Case weights.
    offset : pl.Expr or str, optional
        Offset added to the linear predictor.
    cluster : pl.Expr or str, optional
        Cluster labels: ``z_values`` / ``p_values`` (and ``ordinal_summary``)
        then use ``rms::robcov`` cluster-robust standard errors, also reported
        in ``robust_std_errors`` (intercepts first).
    link : {"logistic", "probit", "loglog", "cloglog", "cauchit"}, default "logistic"
        The link (``orm``'s ``family``).
    penalty : float, default 0.0
        Ridge penalty ``penalty/2 * sum(beta**2)`` on the slopes.
    max_iter : int, default 100
        Maximum Newton iterations.
    tol : float, default 1e-10
        Convergence tolerance of the score.

    Returns
    -------
    pl.Expr
        Struct with ``labels``, ``levels``, ``counts``, ``intercepts``,
        ``thresholds`` (``-intercepts``), ``intercept_std_errors``,
        ``coefficients``, ``std_errors``, ``z_values``, ``p_values``,
        ``robust_std_errors`` (empty unless ``cluster``), ``log_likelihood``,
        ``null_log_likelihood``, ``lr_chisq``, ``lr_df`` (effective d.f.),
        ``lr_p_value``, ``aic``, ``n_observations``, ``iterations``,
        ``converged``.

    Notes
    -----
    Rows with a null / non-finite value in any used column are dropped.
    Validated against R ``rms::orm`` / ``lrm`` / ``robcov`` and
    ``MASS::polr`` on the ``anofox-regression`` 0.12.2 reference fixtures.

    Examples
    --------
    >>> import polars_statistics as ps
    >>> df.group_by("site").agg(ps.ordinal("grade", "age", "dose").alias("fit"))
    """
    return _ordinal_call(
        "pl_ordinal", y, x, weights, offset, cluster, link, penalty, max_iter, tol, 0.95, True
    )


def ordinal_summary(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    cluster: pl.Expr | str | None = None,
    link: Literal["logistic", "probit", "loglog", "cloglog", "cauchit"] = "logistic",
    penalty: float = 0.0,
    conf_level: float = 0.95,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> pl.Expr:
    """Ordinal coefficient summary in tidy format.

    Parameters
    ----------
    y, x, weights, offset, cluster, link, penalty, max_iter, tol
        See :func:`ordinal`.
    conf_level : float, default 0.95
        Confidence level of ``ci_lower``/``ci_upper``.

    Returns
    -------
    pl.Expr
        List of structs with ``term``, ``estimate``, ``std_error``,
        ``statistic`` (Wald z), ``p_value``, ``ci_lower``, ``ci_upper``: one
        row per intercept (``y>=<label>``, the ``rms::orm`` intercept of
        ``P(Y >= label)``) then per slope (``x1..xp``).

    Examples
    --------
    >>> df.select(ps.ordinal_summary("grade", "age").alias("s")).explode("s").unnest("s")
    """
    return _ordinal_call(
        "pl_ordinal_summary", y, x, weights, offset, cluster, link, penalty, max_iter, tol,
        conf_level, True,
    )


def ordinal_predict(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    type: Literal["mean", "lp", "quantile"] = "mean",
    q: float = 0.5,
    quantile_method: Literal["interpolated", "discrete"] = "interpolated",
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    link: Literal["logistic", "probit", "loglog", "cloglog", "cauchit"] = "logistic",
    penalty: float = 0.0,
    conf_level: float = 0.95,
    max_iter: int = 100,
    tol: float = 1e-10,
    name: str | None = None,
) -> pl.Expr:
    """Per-row ordinal predictions: mean, linear predictor or a quantile.

    Refits per group / ``.over()`` partition, then predicts every row with
    finite predictors (the offset is not applied to predictions).

    Parameters
    ----------
    y, x, weights, offset, link, penalty, max_iter, tol
        See :func:`ordinal`.
    type : {"mean", "lp", "quantile"}, default "mean"
        ``"mean"``: ``sum_j y_j P(Y = y_j | x)`` (``rms::Mean.orm``; level
        values, so codes for String / Enum outcomes) with delta-method normal
        limits. ``"lp"``: ``x'beta`` (limits NaN). ``"quantile"``: the
        ``q``-quantile (``rms::Quantile.orm``) with pointwise limits.
    q : float, default 0.5
        Quantile level for ``type="quantile"``.
    quantile_method : {"interpolated", "discrete"}, default "interpolated"
        Interpolate between levels (rms default) or take the smallest level
        whose predicted CDF reaches ``q``.
    conf_level : float, default 0.95
        Level of the limits.
    name : str, optional
        Output prefix (default ``"ordinal_predict"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_prediction``, ``{name}_lower``, ``{name}_upper``.

    Examples
    --------
    >>> df.with_columns(ps.ordinal_predict("y", "x1", type="quantile", q=0.9).alias("p"))
    """
    kind = str(type).lower()
    if kind not in ("mean", "lp", "quantile"):
        raise ValueError(f"type must be 'mean', 'lp' or 'quantile', got {type!r}")
    method = str(quantile_method).lower()
    if method not in _QMETHODS:
        raise ValueError(
            f"quantile_method must be 'interpolated' or 'discrete', got {quantile_method!r}"
        )
    _check_level("q", q)
    return _ordinal_call(
        "pl_ordinal_predict", y, x, weights, offset, None, link, penalty, max_iter, tol,
        conf_level, False,
        kind=kind,
        q=float(q),
        quantile_method=method,
        prefix=name if name is not None else "ordinal_predict",
    )


def ordinal_predict_proba(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    link: Literal["logistic", "probit", "loglog", "cloglog", "cauchit"] = "logistic",
    penalty: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-10,
    name: str | None = None,
) -> pl.Expr:
    """Per-row ordinal class probabilities and the most probable level.

    Parameters
    ----------
    y, x, weights, offset, link, penalty, max_iter, tol
        See :func:`ordinal`.
    name : str, optional
        Output prefix (default ``"ordinal_proba"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_class`` (label of the most probable level) and
        ``{name}_probabilities`` (``List[Float64]`` of ``P(Y = y_j | x)`` in
        level order, matching ``labels`` of :func:`ordinal`). Rows with a
        missing predictor are null.

    Examples
    --------
    >>> df.with_columns(ps.ordinal_predict_proba("grade", "age").alias("p"))
    """
    return _ordinal_call(
        "pl_ordinal_predict_proba", y, x, weights, offset, None, link, penalty, max_iter,
        tol, 0.95, False,
        prefix=name if name is not None else "ordinal_proba",
    )


def ordinal_po_test(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    columns: Sequence[int] | None = None,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    link: Literal["logistic", "probit", "loglog", "cloglog", "cauchit"] = "logistic",
    max_iter: int = 100,
    tol: float = 1e-10,
) -> pl.Expr:
    """Score test of proportional odds (parallel slopes, RMS §13.3).

    The alternative lets each tested predictor have its own slope at every
    cut-point (partial proportional odds); under the null the fitted
    :func:`ordinal` model is the MLE. Dense in the number of levels: meant for
    a modest number of categories.

    Parameters
    ----------
    y, x, weights, offset, link, max_iter, tol
        See :func:`ordinal`.
    columns : sequence of int, optional
        0-based predictor positions tested (all when None).

    Returns
    -------
    pl.Expr
        Struct ``statistic``, ``df`` (``len(columns) * (k - 2)``),
        ``p_value``.

    Examples
    --------
    >>> df.select(ps.ordinal_po_test("grade", "age", "dose").alias("po"))
    """
    cols = [int(c) for c in (columns or [])]
    if any(c < 0 for c in cols):
        raise ValueError("columns must be non-negative")
    return _ordinal_call(
        "pl_ordinal_po_test", y, x, weights, offset, None, link, 0.0, max_iter, tol, 0.95,
        True,
        columns=cols,
    )


# ---------------------------------------------------------------------------
# Continuation-ratio model
# ---------------------------------------------------------------------------


def _cr_call(
    function_name: str,
    y: pl.Expr | str,
    x: tuple,
    weights: pl.Expr | str | None,
    cohort_specific: Sequence[int] | None,
    conf_level: float,
    returns_scalar: bool,
    **extra,
) -> pl.Expr:
    _check_level("conf_level", conf_level)
    cs = [int(c) for c in (cohort_specific or [])]
    if any(c < 0 for c in cs):
        raise ValueError("cohort_specific must be non-negative")
    args = _outcome_args(y)
    kwargs: dict = {
        "cohort_specific": cs,
        "conf_level": float(conf_level),
        "has_weights": weights is not None,
    }
    if weights is not None:
        args.append(_as_expr(weights).cast(pl.Float64))
    args.extend(_as_expr(xi).cast(pl.Float64) for xi in x)
    kwargs.update(extra)
    return _call(function_name, args, kwargs, returns_scalar)


def continuation_ratio(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    cohort_specific: Sequence[int] | None = None,
) -> pl.Expr:
    """Continuation-ratio ordinal model (RMS §13.4), as ``lrm`` on ``rms::cr.setup`` data.

    ``logit P(Y = y_j | Y >= y_j, x) = theta_j + x'gamma`` (plus a
    cohort-specific slope for ``cohort_specific`` predictors),
    ``j = 1..k-1``. Needs at least three outcome levels.

    Parameters
    ----------
    y : pl.Expr or str
        Ordered outcome (numeric, String or Enum; see the module docs).
    *x : pl.Expr or str
        Predictors (no intercept column).
    weights : pl.Expr or str, optional
        Case weights (applied to all of a subject's expanded records).
    cohort_specific : sequence of int, optional
        0-based predictor positions whose slope may differ by cohort.

    Returns
    -------
    pl.Expr
        Struct with ``labels``, ``terms`` (coefficient names: ``Intercept``,
        ``cohort=y>=<label>`` cohort effects relative to the first cohort,
        ``x1..xp``, then ``x<j>:cohort=y>=<label>`` interactions),
        ``levels``, ``coefficients``, ``std_errors``, ``z_values``,
        ``p_values``, ``log_likelihood``, ``aic``, ``n_observations``,
        ``iterations``, ``converged``.

    Examples
    --------
    >>> df.select(ps.continuation_ratio("grade", "age", cohort_specific=[0]).alias("cr"))
    """
    return _cr_call("pl_continuation_ratio", y, x, weights, cohort_specific, 0.95, True)


def continuation_ratio_summary(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    cohort_specific: Sequence[int] | None = None,
    conf_level: float = 0.95,
) -> pl.Expr:
    """Continuation-ratio coefficient summary in tidy format.

    Parameters
    ----------
    y, x, weights, cohort_specific
        See :func:`continuation_ratio`.
    conf_level : float, default 0.95
        Confidence level of ``ci_lower``/``ci_upper``.

    Returns
    -------
    pl.Expr
        List of structs (``term``, ``estimate``, ``std_error``, ``statistic``
        (Wald z), ``p_value``, ``ci_lower``, ``ci_upper``), one per
        coefficient in ``terms`` order.

    Examples
    --------
    >>> df.select(ps.continuation_ratio_summary("grade", "age").alias("s"))
    """
    return _cr_call(
        "pl_continuation_ratio_summary", y, x, weights, cohort_specific, conf_level, True
    )


def continuation_ratio_predict(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    type: Literal["prob", "conditional"] = "prob",
    weights: pl.Expr | str | None = None,
    cohort_specific: Sequence[int] | None = None,
    name: str | None = None,
) -> pl.Expr:
    """Per-row continuation-ratio probabilities and the most probable level.

    Parameters
    ----------
    y, x, weights, cohort_specific
        See :func:`continuation_ratio`.
    type : {"prob", "conditional"}, default "prob"
        ``"prob"``: ``P(Y = y_j | x)`` for every level. ``"conditional"``:
        ``P(Y = y_j | Y >= y_j, x)`` for the first ``k - 1`` levels.
    name : str, optional
        Output prefix (default ``"continuation_ratio_predict"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_class`` (label of the most probable level) and
        ``{name}_probabilities`` (``List[Float64]``).

    Examples
    --------
    >>> df.with_columns(ps.continuation_ratio_predict("grade", "age").alias("p"))
    """
    kind = str(type).lower()
    if kind not in ("prob", "conditional"):
        raise ValueError(f"type must be 'prob' or 'conditional', got {type!r}")
    return _cr_call(
        "pl_continuation_ratio_predict", y, x, weights, cohort_specific, 0.95, False,
        kind=kind,
        prefix=name if name is not None else "continuation_ratio_predict",
    )


# ---------------------------------------------------------------------------
# Multinomial logistic regression
# ---------------------------------------------------------------------------


def _multinomial_call(
    function_name: str,
    y: pl.Expr | str,
    x: tuple,
    weights: pl.Expr | str | None,
    C: float,
    l1_ratio: float,
    with_intercept: bool,
    max_iter: int,
    tol: float,
    returns_scalar: bool,
    **extra,
) -> pl.Expr:
    if not x:
        raise ValueError("at least one predictor is required")
    if not C > 0.0:
        raise ValueError(f"C must be > 0, got {C}")
    if not (0.0 <= l1_ratio <= 1.0):
        raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if not tol > 0.0:
        raise ValueError(f"tol must be > 0, got {tol}")
    args = _outcome_args(y)
    kwargs: dict = {
        "lam": 0.0 if math.isinf(C) else 1.0 / float(C),
        "l1_ratio": float(l1_ratio),
        "with_intercept": bool(with_intercept),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "has_weights": weights is not None,
    }
    if weights is not None:
        args.append(_as_expr(weights).cast(pl.Float64))
    args.extend(_as_expr(xi).cast(pl.Float64) for xi in x)
    kwargs.update(extra)
    return _call(function_name, args, kwargs, returns_scalar)


def multinomial_logistic(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    C: float = 1.0,
    l1_ratio: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> pl.Expr:
    """Multinomial (softmax) logistic regression, as scikit-learn's ``LogisticRegression``.

    Elastic-net penalized: ``sum_i w_i loss_i + (1/C) (l1_ratio ||B||_1 +
    (1 - l1_ratio)/2 ||B||_2^2)`` with unpenalized intercepts.
    ``C=float("inf")`` gives the unpenalized maximum-likelihood fit
    (``nnet::multinom``).

    Parameters
    ----------
    y : pl.Expr or str
        Class labels (numeric, String or Enum; see the module docs; at least
        two classes).
    *x : pl.Expr or str
        Predictors (one or more).
    weights : pl.Expr or str, optional
        Non-negative sample weights.
    C : float, default 1.0
        Inverse penalty strength.
    l1_ratio : float, default 0.0
        Elastic-net mixing (0 ridge, 1 lasso).
    with_intercept : bool, default True
        Fit unpenalized intercepts.
    max_iter : int, default 100
        Maximum proximal Newton iterations.
    tol : float, default 1e-8
        Convergence tolerance.

    Returns
    -------
    pl.Expr
        Struct with ``classes`` (labels), ``class_values`` (values / codes),
        ``coefficients`` (``List[List[Float64]]``: one row per linear
        predictor — a single row, the log-odds of the second class, for two
        classes; one row per class, centred to sum to zero, otherwise),
        ``intercepts``, ``log_likelihood``, ``objective``, ``accuracy``
        (training), ``n_observations``, ``iterations``, ``converged``. No
        standard errors (the penalized fit reports none).

    Examples
    --------
    >>> df.select(ps.multinomial_logistic("species", "x1", "x2", C=10.0).alias("fit"))
    """
    return _multinomial_call(
        "pl_multinomial_logistic", y, x, weights, C, l1_ratio, with_intercept, max_iter, tol,
        True,
    )


def multinomial_logistic_predict(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    weights: pl.Expr | str | None = None,
    C: float = 1.0,
    l1_ratio: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,
    name: str | None = None,
) -> pl.Expr:
    """Per-row predicted class and class probabilities of a multinomial logistic fit.

    Parameters
    ----------
    y, x, weights, C, l1_ratio, with_intercept, max_iter, tol
        See :func:`multinomial_logistic`.
    name : str, optional
        Output prefix (default ``"multinomial_predict"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_class`` (predicted label) and
        ``{name}_probabilities`` (``List[Float64]`` in ``classes`` order).
        Rows with a missing predictor are null.

    Examples
    --------
    >>> df.with_columns(ps.multinomial_logistic_predict("species", "x1", "x2").alias("p"))
    """
    return _multinomial_call(
        "pl_multinomial_logistic_predict", y, x, weights, C, l1_ratio, with_intercept,
        max_iter, tol, False,
        prefix=name if name is not None else "multinomial_predict",
    )
