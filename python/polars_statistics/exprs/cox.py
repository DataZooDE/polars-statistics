"""Cox proportional hazards expressions (``coxph``, ``coxph_summary``,
``coxph_predict``, ``cox_zph``), backed by ``anofox_regression::survival::cox``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_TIES = ("efron", "breslow")
_ZPH_TRANSFORMS = ("km", "rank", "identity", "log")


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _cox_call(
    function_name: str,
    time: pl.Expr | str,
    event: pl.Expr | str,
    x: tuple,
    entry: pl.Expr | str | None,
    weights: pl.Expr | str | None,
    offset: pl.Expr | str | None,
    strata: pl.Expr | str | None,
    cluster: pl.Expr | str | None,
    ties: str,
    ridge: float,
    max_iter: int,
    tol: float,
    conf_level: float,
    timefix: bool,
    returns_scalar: bool,
    **extra,
) -> pl.Expr:
    """Validate the options and build the plugin call; the argument order is
    ``[time, event, entry?, weights?, offset?, strata?, cluster?, *x]``."""
    if not x:
        raise ValueError("at least one covariate is required")
    ties = str(ties).lower()
    if ties not in _TIES:
        raise ValueError(f"unknown ties method {ties!r} (expected 'efron' or 'breslow')")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if not tol > 0.0:
        raise ValueError(f"tol must be > 0, got {tol}")
    if not ridge >= 0.0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level}")
    args = [_as_expr(time).cast(pl.Float64), _as_expr(event)]
    kwargs = {
        "ties": ties,
        "ridge": float(ridge),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "conf_level": float(conf_level),
        "timefix": bool(timefix),
    }
    for key, col, numeric in (
        ("has_entry", entry, True),
        ("has_weights", weights, True),
        ("has_offset", offset, True),
        ("has_strata", strata, False),
        ("has_cluster", cluster, False),
    ):
        kwargs[key] = col is not None
        if col is not None:
            e = _as_expr(col)
            args.append(e.cast(pl.Float64) if numeric else e)
    args.extend(_as_expr(xi).cast(pl.Float64) for xi in x)
    kwargs.update(extra)
    return register_plugin_function(
        plugin_path=LIB,
        function_name=function_name,
        args=args,
        kwargs=kwargs,
        returns_scalar=returns_scalar,
    )


def coxph(
    time: pl.Expr | str,
    event: pl.Expr | str,
    *x: pl.Expr | str,
    entry: pl.Expr | str | None = None,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    strata: pl.Expr | str | None = None,
    cluster: pl.Expr | str | None = None,
    ties: Literal["efron", "breslow"] = "efron",
    ridge: float = 0.0,
    max_iter: int = 20,
    tol: float = 1e-9,
    timefix: bool = True,
) -> pl.Expr:
    """Cox proportional hazards regression as a Polars expression.

    The partial-likelihood fit of R's ``survival::coxph`` (Newton–Raphson
    with step halving), with Efron or Breslow ties, case weights, offsets,
    strata, counting-process ``(entry, time]`` data and an optional ridge
    penalty. Works with ``group_by`` and ``.over``.

    Parameters
    ----------
    time : pl.Expr or str
        Event / censoring (stop) time.
    event : pl.Expr or str
        ``True``/``1`` for an observed event, ``False``/``0`` for a censored
        row. Any other numeric value (e.g. R's 1/2 coding) fails the whole
        fit (all-NaN struct) rather than being misread.
    *x : pl.Expr or str
        Covariates (one or more; no intercept — the baseline hazard absorbs
        it).
    entry : pl.Expr or str, optional
        Entry (start) times for counting-process data ``Surv(entry, time,
        event)`` (left truncation, time-dependent covariates).
    weights : pl.Expr or str, optional
        Case weights.
    offset : pl.Expr or str, optional
        Offset added to the linear predictor.
    strata : pl.Expr or str, optional
        Stratum labels (``strata(s)``): a separate baseline hazard per
        stratum. Any dtype.
    cluster : pl.Expr or str, optional
        Cluster labels (``cluster = id``): ``z_values``/``p_values`` then use
        the cluster-robust standard errors, also reported in
        ``robust_std_errors``.
    ties : {"efron", "breslow"}, default "efron"
        Handling of tied event times.
    ridge : float, default 0.0
        Ridge penalty ``λ/2 Σβ²`` (``ridge(..., theta = λ, scale = FALSE)``).
    max_iter : int, default 20
        Maximum Newton iterations (``coxph.control(iter.max)``).
    tol : float, default 1e-9
        Convergence tolerance ``|1 - ℓ_old/ℓ_new|`` (``coxph.control(eps)``).
    timefix : bool, default True
        Merge near-equal times as ``Surv(..., timefix = TRUE)``.

    Returns
    -------
    pl.Expr
        Struct with ``coefficients`` (log hazard ratios), ``std_errors``
        (model-based), ``z_values``, ``p_values``, ``hazard_ratios``,
        ``robust_std_errors`` (empty unless ``cluster``), ``log_likelihood``,
        ``null_log_likelihood``, ``lr_test``/``lr_p_value``,
        ``wald_test``/``wald_p_value`` and ``score_test``/``score_p_value``
        (model-based), ``concordance`` (Harrell's C), ``dxy``,
        ``r_squared`` (``rms::cph``), ``df``, ``n_observations``,
        ``n_events``, ``iterations``, ``converged``.

    Notes
    -----
    Rows with a null / non-finite value in any used column are dropped.
    Validated against R ``survival::coxph`` and ``rms::cph`` on the
    `anofox-regression` 0.12.2 reference fixtures (lung and Stanford heart
    data).

    Examples
    --------
    >>> import polars_statistics as ps
    >>> df.group_by("site").agg(ps.coxph("time", "status", "age", "sex").alias("cox"))
    """
    return _cox_call(
        "pl_coxph", time, event, x, entry, weights, offset, strata, cluster,
        ties, ridge, max_iter, tol, 0.95, timefix, True,
    )


def coxph_summary(
    time: pl.Expr | str,
    event: pl.Expr | str,
    *x: pl.Expr | str,
    entry: pl.Expr | str | None = None,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    strata: pl.Expr | str | None = None,
    cluster: pl.Expr | str | None = None,
    ties: Literal["efron", "breslow"] = "efron",
    ridge: float = 0.0,
    conf_level: float = 0.95,
    max_iter: int = 20,
    tol: float = 1e-9,
    timefix: bool = True,
) -> pl.Expr:
    """Cox coefficient summary in tidy format, with confidence intervals.

    Parameters
    ----------
    time, event, x, entry, weights, offset, strata, cluster, ties, ridge, max_iter, tol, timefix
        See :func:`coxph`.
    conf_level : float, default 0.95
        Confidence level of ``ci_lower``/``ci_upper``.

    Returns
    -------
    pl.Expr
        List of structs (one per covariate ``x1..xp``) with ``term``,
        ``estimate`` (log hazard ratio), ``std_error`` (cluster-robust when
        ``cluster`` is given), ``statistic`` (Wald z), ``p_value``,
        ``ci_lower``, ``ci_upper`` (log scale; exponentiate for hazard-ratio
        limits).

    Examples
    --------
    >>> df.select(ps.coxph_summary("time", "status", "age", "sex").alias("s")).explode(
    ...     "s"
    ... ).unnest("s")
    """
    return _cox_call(
        "pl_coxph_summary", time, event, x, entry, weights, offset, strata, cluster,
        ties, ridge, max_iter, tol, conf_level, timefix, True,
    )


def coxph_predict(
    time: pl.Expr | str,
    event: pl.Expr | str,
    *x: pl.Expr | str,
    type: Literal["lp", "risk", "survival"] = "lp",
    t: float | None = None,
    entry: pl.Expr | str | None = None,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    strata: pl.Expr | str | None = None,
    ties: Literal["efron", "breslow"] = "efron",
    ridge: float = 0.0,
    conf_level: float = 0.95,
    max_iter: int = 20,
    tol: float = 1e-9,
    timefix: bool = True,
    name: str | None = None,
) -> pl.Expr:
    """Per-row Cox predictions: linear predictor, relative risk or ``S(t | x)``.

    Refits per group/``.over()`` partition with the same options as
    :func:`coxph`, then predicts every row with finite covariates (and a
    stratum, when stratified), including rows whose time/event is null.

    Parameters
    ----------
    time, event, x, entry, weights, offset, strata, ties, ridge, max_iter, tol, timefix
        See :func:`coxph`.
    type : {"lp", "risk", "survival"}, default "lp"
        ``"lp"``: the uncentred linear predictor ``x'β`` (+ the row's
        offset); R's ``predict(type = "lp")`` centres at the covariate
        means, so the two differ by a constant. ``"risk"``: ``exp(lp)``.
        ``"survival"``: ``S(t | x)`` of ``survfit(fit, newdata)`` in the
        row's stratum (offset ignored), with log-scale confidence limits.
    t : float, optional
        Time for ``type="survival"`` (required there, ``>= 0``).
    conf_level : float, default 0.95
        Level of the survival confidence limits.
    name : str, optional
        Output prefix (default ``"coxph_predict"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_prediction``, ``{name}_lower``, ``{name}_upper``
        (limits are NaN for ``"lp"``/``"risk"``).

    Examples
    --------
    >>> df.with_columns(
    ...     ps.coxph_predict("time", "status", "age", type="survival", t=365.0).alias("p")
    ... )
    """
    kind = str(type).lower()
    if kind not in ("lp", "risk", "survival"):
        raise ValueError(f"type must be 'lp', 'risk' or 'survival', got {type!r}")
    if kind == "survival" and (t is None or not t >= 0.0):
        raise ValueError("type='survival' needs a time t >= 0")
    return _cox_call(
        "pl_coxph_predict", time, event, x, entry, weights, offset, strata, None,
        ties, ridge, max_iter, tol, conf_level, timefix, False,
        kind=kind,
        t=float(t) if t is not None else float("nan"),
        prefix=name if name is not None else "coxph_predict",
    )


def cox_zph(
    time: pl.Expr | str,
    event: pl.Expr | str,
    *x: pl.Expr | str,
    transform: Literal["km", "rank", "identity", "log"] = "km",
    entry: pl.Expr | str | None = None,
    weights: pl.Expr | str | None = None,
    offset: pl.Expr | str | None = None,
    strata: pl.Expr | str | None = None,
    ties: Literal["efron", "breslow"] = "efron",
    ridge: float = 0.0,
    max_iter: int = 20,
    tol: float = 1e-9,
    timefix: bool = True,
) -> pl.Expr:
    """Grambsch–Therneau test of proportional hazards, as ``survival::cox.zph``.

    Fits :func:`coxph`, then runs the score test (survival >= 3) for adding
    the time-varying covariates ``g(t) x`` with ``g`` the transformed event
    time. One test per covariate plus the global test.

    Parameters
    ----------
    time, event, x, entry, weights, offset, strata, ties, ridge, max_iter, tol, timefix
        See :func:`coxph`.
    transform : {"km", "rank", "identity", "log"}, default "km"
        Time transformation (``cox.zph(transform = )``).

    Returns
    -------
    pl.Expr
        Struct with per-covariate lists ``term``, ``chisq``, ``df``,
        ``p_value`` and the scalars ``global_chisq``, ``global_df``,
        ``global_p_value``.

    Examples
    --------
    >>> df.select(ps.cox_zph("time", "status", "age", "sex").alias("zph"))
    """
    tr = str(transform).lower()
    if tr not in _ZPH_TRANSFORMS:
        raise ValueError(
            f"unknown transform {transform!r} (expected 'km', 'rank', 'identity' or 'log')"
        )
    return _cox_call(
        "pl_cox_zph", time, event, x, entry, weights, offset, strata, None,
        ties, ridge, max_iter, tol, 0.95, timefix, True,
        transform=tr,
    )
