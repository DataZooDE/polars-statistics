"""Non-parametric survival analysis as Polars expressions: Kaplan-Meier and log-rank.

Wraps anofox-statistics 0.10.1's ``survival`` module, which matches R
``survival::survfit`` (Kaplan-Meier with Greenwood standard errors) and
``survival::survdiff`` (k-group log-rank test).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_CONF_TYPES = ("log", "log-log", "plain")


def _col(x: pl.Expr | str) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def kaplan_meier(
    time: pl.Expr | str,
    event: pl.Expr | str,
    conf_type: Literal["log", "log-log", "plain"] = "log",
    conf_level: float = 0.95,
) -> pl.Expr:
    """
    Kaplan-Meier survival curve with Greenwood standard errors.

    Matches R's ``survfit(Surv(time, event) ~ 1, conf.type = conf_type,
    conf.int = conf_level)``. Works with ``select``, ``group_by().agg()`` (one
    curve per group) and ``over`` (the group's curve broadcast to its rows).

    Parameters
    ----------
    time : pl.Expr or str
        Follow-up times.
    event : pl.Expr or str
        Event indicator: boolean, or numeric 1 (event observed) / 0
        (right-censored).
    conf_type : {"log", "log-log", "plain"}, default "log"
        Transformation of the pointwise confidence interval, as R's
        ``conf.type``: ``"log"`` is ``exp(log S +- z se)`` with the upper
        bound capped at 1 (R's default), ``"log-log"`` the complementary
        log-log interval, ``"plain"`` ``S +- z S se`` clipped to ``[0, 1]``.
    conf_level : float, default 0.95
        Confidence level of ``ci_lower`` / ``ci_upper``.

    Returns
    -------
    pl.Expr
        Expression returning struct{time: list[f64], n_risk: list[u32],
        n_event: list[u32], n_censor: list[u32], survival: list[f64],
        std_err: list[f64], ci_lower: list[f64], ci_upper: list[f64], n: u32,
        std_err_log: list[f64]}. The list fields are parallel, one entry per
        distinct observed time (event or censoring) in increasing order, as
        the rows of an R ``survfit`` object; explode them with
        ``.explode([...])`` after unnesting to get one row per time.
        ``std_err`` is the Greenwood standard error of ``S(t)`` (R
        ``summary(fit)$std.err``; NaN once ``S(t) = 0``). ``std_err_log`` is
        the standard error of ``log S(t)``, i.e. of the cumulative hazard (R
        ``fit$std.err``; ``inf`` once ``S(t) = 0``). ``n`` is the number of
        observations used.

    Notes
    -----
    Ties are handled as in R: subjects censored at an event time are still at
    risk at that time. Before the first event the interval collapses to
    ``S(t) = 1`` (``"log-log"`` gives NaN there, as R's ``NA``); once
    ``S(t) = 0`` the bounds are NaN. Rows with a null or non-finite time or a
    null event are dropped; no usable rows give empty lists and a null ``n``.

    Raises
    ------
    ValueError
        If ``conf_type`` is not one of the three names or ``conf_level`` is
        not in (0, 1).
    polars.exceptions.ComputeError
        At evaluation, if an event value is not 0 / 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame(
    ...     {"time": [1, 2, 2, 2, 3, 3, 4, 5, 5, 6], "event": [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]}
    ... )
    >>> km = df.select(ps.kaplan_meier("time", "event").alias("km")).unnest("km")
    >>> km.select(pl.exclude("n")).explode(pl.all())
    """
    if conf_type not in _CONF_TYPES:
        raise ValueError(f"conf_type must be one of {_CONF_TYPES!r}, got {conf_type!r}")
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level!r}")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_kaplan_meier",
        args=[
            _col(time).cast(pl.Float64),
            _col(event).cast(pl.Float64),
            pl.lit(conf_type, dtype=pl.String),
            pl.lit(conf_level, dtype=pl.Float64),
        ],
        returns_scalar=True,
    )


def log_rank(
    time: pl.Expr | str,
    event: pl.Expr | str,
    group: pl.Expr | str,
) -> pl.Expr:
    """
    Log-rank test of equal survival in two or more groups.

    Matches R's ``survdiff(Surv(time, event) ~ group)`` (``rho = 0``). Long
    format: one ``time``, one ``event`` and one ``group`` label column. Works
    with ``select`` and ``group_by().agg()`` (one test per outer group).

    Parameters
    ----------
    time : pl.Expr or str
        Follow-up times.
    event : pl.Expr or str
        Event indicator: boolean, or numeric 1 (event observed) / 0
        (right-censored).
    group : pl.Expr or str
        Group labels. Cast to ``pl.String``; groups are ordered by sorted
        label (so numeric labels sort as strings: zero-pad them if the order
        matters).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, df: f64, p_value: f64,
        groups: list[str], n: list[u32], observed: list[f64],
        expected: list[f64]}. ``statistic`` is the chi-squared statistic
        ``(O - E)' V^- (O - E)`` and ``df`` the number of groups with a
        positive expected count minus one. ``groups``, ``n`` (observations),
        ``observed`` and ``expected`` (events under H0) are parallel lists,
        one entry per group in sorted-label order (R's factor levels).

    Notes
    -----
    Rows with a null or non-finite time, a null event or a null group are
    dropped. Fewer than 2 groups, no rows or a singular variance matrix give
    NaN statistics and empty lists, never an exception.

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, if an event value is not 0 / 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame(
    ...     {
    ...         "time": [1, 2, 2, 2, 3, 3, 4, 5, 5, 6],
    ...         "event": [1, 1, 0, 1, 0, 1, 1, 0, 1, 1],
    ...         "arm": ["a", "b", "a", "b", "a", "b", "a", "b", "b", "a"],
    ...     }
    ... )
    >>> df.select(ps.log_rank("time", "event", "arm").alias("lr")).unnest("lr")
    """
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_log_rank",
        args=[
            _col(time).cast(pl.Float64),
            _col(event).cast(pl.Float64),
            _col(group).cast(pl.String),
        ],
        returns_scalar=True,
    )
