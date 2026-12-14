"""Generalized least squares expressions (``gls``, ``gls_summary``,
``gls_predict``), backed by ``anofox_regression::solvers::GlsRegressor``
(R's ``nlme::gls``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_CORRELATIONS = (
    "independent",
    "compound_symmetry",
    "ar1",
    "car1",
    "exponential",
    "gaussian",
    "linear",
    "spherical",
    "unstructured",
)
_SPATIAL = ("exponential", "gaussian", "linear", "spherical")
_VARIANCES = ("constant", "ident", "power", "exponential")

CorrelationName = Literal[
    "independent",
    "compound_symmetry",
    "ar1",
    "car1",
    "exponential",
    "gaussian",
    "linear",
    "spherical",
    "unstructured",
]
VarianceName = Literal["constant", "ident", "power", "exponential"]


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _gls_call(
    function_name: str,
    y: pl.Expr | str,
    x: tuple,
    group: pl.Expr | str,
    time: pl.Expr | str | None,
    variance_covariate: pl.Expr | str | None,
    correlation: str,
    nugget: bool,
    variance: str,
    method: str,
    with_intercept: bool,
    conf_level: float,
    max_iter: int,
    returns_scalar: bool,
    **extra,
) -> pl.Expr:
    """Validate and build the call; args are
    ``[y, group, time?, variance_covariate?, *x]``."""
    correlation = str(correlation).lower()
    if correlation not in _CORRELATIONS:
        raise ValueError(
            f"unknown correlation {correlation!r} (expected one of {', '.join(_CORRELATIONS)})"
        )
    if nugget and correlation not in _SPATIAL:
        raise ValueError("nugget=True needs a spatial correlation")
    variance = str(variance).lower()
    if variance not in _VARIANCES:
        raise ValueError(
            f"unknown variance {variance!r} (expected one of {', '.join(_VARIANCES)})"
        )
    if (variance != "constant") != (variance_covariate is not None):
        raise ValueError(
            f"variance={variance!r} "
            + ("needs" if variance != "constant" else "takes no")
            + " variance_covariate"
        )
    method = str(method).lower()
    if method not in ("reml", "ml"):
        raise ValueError(f"method must be 'reml' or 'ml', got {method!r}")
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    args = [_as_expr(y).cast(pl.Float64), _as_expr(group)]
    if time is not None:
        args.append(_as_expr(time).cast(pl.Float64))
    if variance_covariate is not None:
        vc = _as_expr(variance_covariate)
        args.append(vc if variance == "ident" else vc.cast(pl.Float64))
    args.extend(_as_expr(xi).cast(pl.Float64) for xi in x)
    kwargs = {
        "correlation": correlation,
        "nugget": bool(nugget),
        "variance": variance,
        "method": method,
        "with_intercept": bool(with_intercept),
        "conf_level": float(conf_level),
        "max_iter": int(max_iter),
        "has_time": time is not None,
        "has_variance_covariate": variance_covariate is not None,
    }
    kwargs.update(extra)
    return register_plugin_function(
        plugin_path=LIB,
        function_name=function_name,
        args=args,
        kwargs=kwargs,
        returns_scalar=returns_scalar,
    )


def gls(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    group: pl.Expr | str,
    time: pl.Expr | str | None = None,
    correlation: CorrelationName = "independent",
    nugget: bool = False,
    variance: VarianceName = "constant",
    variance_covariate: pl.Expr | str | None = None,
    method: Literal["reml", "ml"] = "reml",
    with_intercept: bool = True,
    conf_level: float = 0.95,
    max_iter: int = 500,
) -> pl.Expr:
    """Generalized least squares for correlated (longitudinal) data, as ``nlme::gls``.

    ``y = X beta + e`` with ``Var(e_g) = sigma^2 A_g R_g A_g`` within each
    ``group`` (subject); different groups are independent. The
    variance–covariance parameters maximise the REML (default) or ML
    log-likelihood. Works with ``group_by`` and ``.over`` (each partition is
    fitted separately; ``group`` defines the correlated blocks within it).

    Parameters
    ----------
    y : pl.Expr or str
        Response.
    *x : pl.Expr or str
        Fixed-effect predictors (no intercept column).
    group : pl.Expr or str
        Subject / group labels (any dtype) — keyword-only.
    time : pl.Expr or str, optional
        Time of each row for ``ar1`` (integer times), ``car1``, the spatial
        structures and ``unstructured``. Default: the row's position within
        its group in data order (``form = ~ 1 | id``).
    correlation : str, default "independent"
        ``"independent"``, ``"compound_symmetry"`` (``corCompSymm``),
        ``"ar1"`` (``corAR1``), ``"car1"`` (``corCAR1``), ``"exponential"``,
        ``"gaussian"``, ``"linear"``, ``"spherical"`` (``corExp`` /
        ``corGaus`` / ``corLin`` / ``corSpher``) or ``"unstructured"``
        (``corSymm``).
    nugget : bool, default False
        Estimate a nugget (spatial structures only).
    variance : {"constant", "ident", "power", "exponential"}, default "constant"
        Variance function ``varIdent`` (per-stratum SD ratio), ``varPower``
        (``|v|^delta``) or ``varExp`` (``exp(delta v)``).
    variance_covariate : pl.Expr or str, optional
        The ``ident`` strata (any dtype; the first row's stratum is the
        reference) or the ``power`` / ``exponential`` covariate ``v``.
    method : {"reml", "ml"}, default "reml"
        Estimation method.
    with_intercept : bool, default True
        Prepend an intercept.
    conf_level : float, default 0.95
        Level of the coefficient and variance-parameter intervals.
    max_iter : int, default 500
        Maximum L-BFGS iterations for the variance–covariance parameters.

    Returns
    -------
    pl.Expr
        Struct with ``coefficients`` (intercept first), ``std_errors``,
        ``t_values``, ``p_values`` (``N - p`` d.f.), ``conf_interval_lower``,
        ``conf_interval_upper``, ``correlation_params`` (+ ``_lower`` /
        ``_upper``), ``variance_params`` (+ ``_lower`` / ``_upper``),
        ``sigma`` (+ ``sigma_lower`` / ``sigma_upper``), ``log_likelihood``,
        ``aic``, ``bic``, ``df_residual``, ``n_params``, ``n_observations``,
        ``n_groups``, ``iterations``, ``converged``.

    Notes
    -----
    Rows with a null / non-finite value in any used column are dropped
    (remaining rows keep their order). Validated against R ``nlme::gls`` on
    the ``anofox-regression`` 0.12.2 reference fixtures.

    Examples
    --------
    >>> import polars_statistics as ps
    >>> df.select(ps.gls("y", "trt", "week", group="id", time="week", correlation="car1"))
    """
    return _gls_call(
        "pl_gls", y, x, group, time, variance_covariate, correlation, nugget, variance,
        method, with_intercept, conf_level, max_iter, True,
    )


def gls_summary(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    group: pl.Expr | str,
    time: pl.Expr | str | None = None,
    correlation: CorrelationName = "independent",
    nugget: bool = False,
    variance: VarianceName = "constant",
    variance_covariate: pl.Expr | str | None = None,
    method: Literal["reml", "ml"] = "reml",
    with_intercept: bool = True,
    conf_level: float = 0.95,
    max_iter: int = 500,
) -> pl.Expr:
    """GLS coefficient summary in tidy format (``summary.gls``).

    Parameters
    ----------
    y, x, group, time, correlation, nugget, variance, variance_covariate, method, with_intercept, conf_level, max_iter
        See :func:`gls`.

    Returns
    -------
    pl.Expr
        List of structs (``intercept`` then ``x1..xp``) with ``term``,
        ``estimate``, ``std_error``, ``statistic`` (t on ``N - p`` d.f.),
        ``p_value``, ``ci_lower``, ``ci_upper``.

    Examples
    --------
    >>> df.select(ps.gls_summary("y", "trt", group="id", correlation="ar1").alias("s"))
    """
    return _gls_call(
        "pl_gls_summary", y, x, group, time, variance_covariate, correlation, nugget,
        variance, method, with_intercept, conf_level, max_iter, True,
    )


def gls_predict(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    group: pl.Expr | str,
    time: pl.Expr | str | None = None,
    correlation: CorrelationName = "independent",
    nugget: bool = False,
    variance: VarianceName = "constant",
    variance_covariate: pl.Expr | str | None = None,
    method: Literal["reml", "ml"] = "reml",
    with_intercept: bool = True,
    conf_level: float = 0.95,
    max_iter: int = 500,
    name: str | None = None,
) -> pl.Expr:
    """Per-row GLS predicted means with confidence intervals.

    Refits per partition, then predicts ``x'beta`` for every row with finite
    predictors, with the interval ``± t_{N-p} sqrt(x'Vx)`` for the mean.

    Parameters
    ----------
    y, x, group, time, correlation, nugget, variance, variance_covariate, method, with_intercept, conf_level, max_iter
        See :func:`gls`.
    name : str, optional
        Output prefix (default ``"gls_predict"``).

    Returns
    -------
    pl.Expr
        Struct ``{name}_prediction``, ``{name}_lower``, ``{name}_upper``.

    Examples
    --------
    >>> df.with_columns(ps.gls_predict("y", "trt", group="id", correlation="ar1").alias("p"))
    """
    return _gls_call(
        "pl_gls_predict", y, x, group, time, variance_covariate, correlation, nugget,
        variance, method, with_intercept, conf_level, max_iter, False,
        prefix=name if name is not None else "gls_predict",
    )
