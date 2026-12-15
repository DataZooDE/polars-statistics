"""Response-transformation expressions (RMS Ch 16): the Box–Cox transform and its
profile likelihood (``box_cox_transform``, ``box_cox_inverse``, ``box_cox``),
Duan's smearing back-transformation (``smearing_estimate``) and additive
regression with optimal transformations of both sides (``areg``), backed by
``anofox_regression::transform``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _check_lambda(lambda_: float) -> float:
    lam = float(lambda_)
    if lam != lam or lam in (float("inf"), float("-inf")):
        raise ValueError(f"lambda_ must be finite, got {lambda_}")
    return lam


def box_cox_transform(y: pl.Expr | str, lambda_: float) -> pl.Expr:
    """Box–Cox transform ``(y^λ - 1) / λ`` (``log y`` at ``λ = 0``).

    Parameters
    ----------
    y : pl.Expr or str
        Positive values (a non-positive value gives NaN).
    lambda_ : float
        The power, e.g. the ``lambda`` of :func:`box_cox`.

    Returns
    -------
    pl.Expr
        Float64, elementwise.

    Examples
    --------
    >>> df.with_columns(ps.box_cox_transform("y", 0.5).alias("y_bc"))
    """
    lam = _check_lambda(lambda_)
    v = _as_expr(y).cast(pl.Float64)
    pos = pl.when(v > 0)
    if lam == 0.0:
        return pos.then(v.log()).otherwise(float("nan"))
    return pos.then((v.pow(lam) - 1.0) / lam).otherwise(float("nan"))


def box_cox_inverse(z: pl.Expr | str, lambda_: float) -> pl.Expr:
    """Inverse Box–Cox transform ``(λz + 1)^(1/λ)`` (``exp z`` at ``λ = 0``).

    ``z`` with ``λz + 1 <= 0`` is the transform of no positive ``y`` and gives
    NaN (as ``forecast::InvBoxCox`` for ``λ < 0``).

    Parameters
    ----------
    z : pl.Expr or str
        Values on the transformed scale.
    lambda_ : float

    Returns
    -------
    pl.Expr
        Float64, elementwise.

    Examples
    --------
    >>> df.with_columns(ps.box_cox_inverse("pred", 0.5).alias("y_hat"))
    """
    lam = _check_lambda(lambda_)
    v = _as_expr(z).cast(pl.Float64)
    if lam == 0.0:
        return v.exp()
    base = v * lam + 1.0
    return pl.when(base > 0).then(base.pow(1.0 / lam)).otherwise(float("nan"))


def box_cox(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    lambdas: Sequence[float] | None = None,
    add_intercept: bool = True,
    conf_level: float = 0.95,
) -> pl.Expr:
    """Box–Cox profile likelihood of ``λ``, as ``MASS::boxcox(lm(y ~ x))``.

    Parameters
    ----------
    y : pl.Expr or str
        Positive response.
    *x : pl.Expr or str
        Predictors of the linear model (none: ``y ~ 1``).
    lambdas : sequence of float, optional
        Grid of ``λ`` at which the profile is reported (default MASS's
        ``seq(-2, 2, 0.1)``); ``λ̂`` and the interval are searched within its
        range.
    add_intercept : bool, default True
        Fit the linear model with an intercept.
    conf_level : float, default 0.95
        Level of the likelihood-ratio interval of ``λ``.

    Returns
    -------
    pl.Expr
        Struct with ``lambda`` (the maximising ``λ̂``), ``max_log_likelihood``,
        ``ci_lower`` / ``ci_upper`` (NaN when the profile stays above the cut to
        the grid's end), the grid ``lambdas`` and its profile
        ``log_likelihood`` (MASS's scale), and ``n_observations``. Rows with a
        null / non-finite value are dropped.

    Examples
    --------
    >>> bc = df.select(ps.box_cox("y", "x1", "x2").alias("bc"))["bc"][0]
    >>> bc["lambda"], bc["ci_lower"], bc["ci_upper"]
    """
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level}")
    grid = None
    if lambdas is not None:
        grid = [float(v) for v in lambdas]
        if not grid:
            raise ValueError("lambdas must be non-empty")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_box_cox",
        args=[_as_expr(e).cast(pl.Float64) for e in (y, *x)],
        kwargs={
            "lambdas": grid,
            "with_intercept": bool(add_intercept),
            "conf_level": float(conf_level),
        },
        returns_scalar=True,
    )


_TRANSFORMS = ("log", "box_cox", "sqrt", "identity")
_STATISTICS = ("mean", "median", "quantile", "fitted")


def smearing_estimate(
    lp: pl.Expr | str,
    residuals: pl.Expr | str,
    transform: Literal["log", "box_cox", "sqrt", "identity"] = "log",
    *,
    lambda_: float = 0.0,
    statistic: Literal["mean", "median", "quantile", "fitted"] = "mean",
    q: float = 0.5,
) -> pl.Expr:
    """Duan's smearing estimate on the original scale, as ``Hmisc::smearingEst``.

    For a model of ``g(Y)`` with linear predictors ``lp`` and residuals ``r``:
    ``mean`` is ``mean_i g⁻¹(lp + r_i)`` (Duan's estimate of ``E[Y | x]``),
    ``median`` / ``quantile`` are ``g⁻¹(lp + quantile of r)``, and ``fitted``
    the naive ``g⁻¹(lp)``.

    Parameters
    ----------
    lp : pl.Expr or str
        Linear predictors (transformed scale) to back-transform.
    residuals : pl.Expr or str
        The model's residuals (transformed scale); all finite values of the
        group are used for every row.
    transform : {"log", "box_cox", "sqrt", "identity"}, default "log"
        The transform ``g`` of the model; its inverse is applied.
    lambda_ : float, default 0.0
        ``λ`` of a ``"box_cox"`` transform.
    statistic : {"mean", "median", "quantile", "fitted"}, default "mean"
    q : float, default 0.5
        Quantile for ``statistic="quantile"`` (type-7).

    Returns
    -------
    pl.Expr
        Float64, one value per ``lp`` row (null where ``lp`` is null).

    Examples
    --------
    >>> df.with_columns(
    ...     ps.smearing_estimate("lp", "resid", "log").alias("mean_y")
    ... )
    """
    transform_l = str(transform).lower()
    if transform_l not in _TRANSFORMS:
        raise ValueError(f"transform must be one of {_TRANSFORMS}, got {transform!r}")
    statistic_l = str(statistic).lower()
    if statistic_l not in _STATISTICS:
        raise ValueError(f"statistic must be one of {_STATISTICS}, got {statistic!r}")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_smearing_estimate",
        args=[_as_expr(lp).cast(pl.Float64), _as_expr(residuals).cast(pl.Float64)],
        kwargs={
            "transform": transform_l,
            "lambda_": _check_lambda(lambda_),
            "statistic": statistic_l,
            "q": float(q),
        },
    )


_AREG_TYPES = ("s", "l", "c")


def _check_areg_type(t: str, what: str) -> str:
    t = str(t).lower()
    if t not in _AREG_TYPES:
        raise ValueError(f"{what} must be 's', 'l' or 'c', got {t!r}")
    return t


def areg(
    y: pl.Expr | str,
    *x: pl.Expr | str,
    nk: int = 4,
    x_types: Sequence[str] | None = None,
    y_type: Literal["s", "l", "c"] = "s",
) -> pl.Expr:
    """Additive regression with optimal transformations of both sides, as
    ``Hmisc::areg``.

    Each predictor and the response are expanded into a restricted cubic
    spline (``"s"``), kept linear (``"l"``) or dummy-coded (``"c"``); the first
    canonical correlation between the bases gives the transformations that
    maximise R². Use :class:`Areg` for the transformed values, predictions,
    the inverse response transformation and bootstrap optimism.

    Parameters
    ----------
    y : pl.Expr or str
        Response.
    *x : pl.Expr or str
        Predictors (categorical ones as numeric codes).
    nk : int, default 4
        Number of spline knots; 0 makes every spline linear.
    x_types : sequence of {"s", "l", "c"}, optional
        Type per predictor (default all ``"s"``).
    y_type : {"s", "l", "c"}, default "s"

    Returns
    -------
    pl.Expr
        Struct with ``r_squared``, ``mad`` / ``med`` (mean / median
        ``|y - ŷ|`` on the original scale; NaN if the response transformation
        is not monotone), ``x_coefficients`` and ``y_coefficients`` (each led
        by the intercept), ``y_knots``, ``x_df`` (basis columns per predictor),
        ``y_df`` and ``n_observations``. Rows with a null / non-finite value
        are dropped.

    Examples
    --------
    >>> df.select(ps.areg("y", "x1", "x2", "g", x_types=["s", "s", "c"]).alias("a"))
    """
    if not x:
        raise ValueError("areg needs at least one predictor")
    if nk < 0 or nk in (1, 2):
        raise ValueError(f"nk must be 0 or >= 3, got {nk}")
    types = None
    if x_types is not None:
        types = [_check_areg_type(t, "x_types entries") for t in x_types]
        if len(types) != len(x):
            raise ValueError(f"x_types has {len(types)} entries for {len(x)} predictors")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_areg",
        args=[_as_expr(e).cast(pl.Float64) for e in (y, *x)],
        kwargs={"nk": int(nk), "x_types": types, "y_type": _check_areg_type(y_type, "y_type")},
        returns_scalar=True,
    )
