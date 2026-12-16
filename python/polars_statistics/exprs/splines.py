"""Regression-spline basis expressions (``rcs``, ``lsp``, ``bspline``) and their
knot helpers (``rcs_knots``, ``bspline_knots``), backed by
``anofox_regression::splines``.

The basis expressions keep the input length and return a struct with one field
per basis column, so ``.struct.unnest()`` (or ``.struct.field(...)``) gives the
design columns. Knots placed from the data are computed per group inside
``group_by`` / ``over``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _basis_name(e: pl.Expr) -> str:
    """Planned output name of the input (base of the basis field names)."""
    try:
        return str(e.meta.output_name())
    except Exception:  # noqa: BLE001 - undetermined name (e.g. a literal)
        return "x"


def _knots_list(knots: Sequence[float] | None, what: str) -> list[float] | None:
    if knots is None:
        return None
    out = [float(k) for k in knots]
    if any(k != k or k in (float("inf"), float("-inf")) for k in out):
        raise ValueError(f"{what}: knots must be finite")
    return out


def _rcs_kwargs(
    knots: Sequence[float] | None, n_knots: int, norm: int, fractied: float
) -> dict:
    kn = _knots_list(knots, "rcs")
    if kn is not None and len(set(kn)) < 3:
        raise ValueError("rcs: at least 3 distinct knots are required")
    if kn is None and n_knots < 3:
        raise ValueError(f"rcs: n_knots must be >= 3, got {n_knots}")
    if norm not in (0, 1, 2):
        raise ValueError(f"rcs: norm must be 0, 1 or 2, got {norm}")
    if not (0.0 <= fractied <= 1.0):
        raise ValueError(f"rcs: fractied must be in [0, 1], got {fractied}")
    return {"knots": kn, "n_knots": int(n_knots), "norm": int(norm), "fractied": float(fractied)}


def rcs(
    x: pl.Expr | str,
    n_knots: int = 5,
    *,
    knots: Sequence[float] | None = None,
    norm: Literal[0, 1, 2] = 2,
    fractied: float = 0.05,
) -> pl.Expr:
    """Restricted cubic spline basis, as ``rms::rcs`` / ``Hmisc::rcspline.eval``.

    Returns the ``k - 1`` basis columns of a restricted (natural) cubic spline
    with ``k`` knots: ``x`` itself and ``k - 2`` nonlinear terms, linear beyond
    the outer knots.

    Parameters
    ----------
    x : pl.Expr or str
        The variable.
    n_knots : int, default 5
        Number of knots placed at the default quantiles of RMS Table 2.3
        (``Hmisc::rcspline.eval(x, nk=)``) when ``knots`` is not given. 3–5 is
        usual; 4 for moderate samples.
    knots : sequence of float, optional
        Explicit knots (sorted and de-duplicated; at least 3). Use them to
        evaluate the basis of a fitted model on new data.
    norm : {0, 1, 2}, default 2
        Normalisation of the nonlinear terms: 0 none, 1 by the cube of the last
        interval, 2 by ``(t_k - t_1)^2`` (rms default; terms on the scale of x).
    fractied : float, default 0.05
        Tied-extreme fraction of ``rcspline.eval``: an extreme value with at
        least this share of the data is set apart before placing the knots.

    Returns
    -------
    pl.Expr
        Struct with fields ``x``, ``x'``, ``x''``, ... (rms names, the input
        column's name primed), one row per input row. Null input rows give null
        fields; non-finite values are ignored when placing knots.

    Notes
    -----
    The width of the struct is fixed by ``n_knots`` (or ``len(knots)``). When
    the data have too few distinct values for ``n_knots`` default knots (R then
    returns fewer), the expression raises; use :func:`rcs_knots` to see the
    knots R would place, or pass fewer knots. Validated against
    ``Hmisc::rcspline.eval`` and ``rms::rcs``.

    Examples
    --------
    >>> df.select(ps.rcs("age", 4).struct.unnest())
    >>> df.select(ps.ols_formula("y ~ rcs(age, 4) + sex"))  # as a formula term
    """
    kwargs = _rcs_kwargs(knots, n_knots, norm, fractied)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_rcs",
        args=[_as_expr(x).cast(pl.Float64)],
        kwargs={"name": _basis_name(_as_expr(x))} | kwargs,
        is_elementwise=knots is not None,
    )


def rcs_knots(
    x: pl.Expr | str,
    n_knots: int = 5,
    *,
    norm: Literal[0, 1, 2] = 2,
    fractied: float = 0.05,
) -> pl.Expr:
    """Default knots of a restricted cubic spline.

    ``Hmisc::rcspline.eval(x, nk=n_knots, knots.only=TRUE)``: ``n_knots``
    type-7 quantiles from RMS Table 2.3 (outer quantiles 0.10 for 3 knots, 0.05
    for 4–6, 0.025 for 7+), with ``rcspline.eval``'s handling of heavy ties and
    few distinct values (then fewer knots are returned) and, below 100 values,
    the outer knots moved to the 5th smallest and largest value.

    Parameters
    ----------
    x : pl.Expr or str
        The variable (non-finite values ignored).
    n_knots : int, default 5
    norm, fractied
        See :func:`rcs`.

    Returns
    -------
    pl.Expr
        ``List(Float64)`` of knots, one value per group (an aggregation).

    Examples
    --------
    >>> df.group_by("site").agg(ps.rcs_knots("age", 4).alias("knots"))
    """
    kwargs = _rcs_kwargs(None, n_knots, norm, fractied)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_rcs_knots",
        args=[_as_expr(x).cast(pl.Float64)],
        kwargs=kwargs,
        returns_scalar=True,
    )


def lsp(x: pl.Expr | str, knots: Sequence[float]) -> pl.Expr:
    """Linear spline basis, as ``rms::lsp``.

    Parameters
    ----------
    x : pl.Expr or str
        The variable.
    knots : sequence of float
        The knots (sorted and de-duplicated; at least one).

    Returns
    -------
    pl.Expr
        Struct with fields ``x``, ``x'``, ``x''``, ...: ``x`` and the hinge
        terms ``(x - t_j)+`` (the nonlinear part, as in rms).

    Examples
    --------
    >>> df.select(ps.lsp("dose", [1.0, 2.0]).struct.unnest())
    """
    kn = _knots_list(knots, "lsp")
    if not kn:
        raise ValueError("lsp: at least one knot is required")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_lsp",
        args=[_as_expr(x).cast(pl.Float64)],
        kwargs={"name": _basis_name(_as_expr(x))} | {"knots": kn},
        is_elementwise=True,
    )


_PLACEMENTS = ("uniform", "quantile")
_EXTRAPOLATIONS = ("constant", "linear", "continue", "periodic", "error")


def _bspline_kwargs(
    knots: Sequence[float] | None,
    n_knots: int,
    degree: int,
    knot_placement: str,
    extrapolation: str,
    include_bias: bool,
) -> dict:
    kn = _knots_list(knots, "bspline")
    if kn is not None:
        if len(kn) < 2:
            raise ValueError("bspline: at least 2 knots are required")
        if any(b <= a for a, b in zip(kn, kn[1:])):
            raise ValueError("bspline: knots must be strictly increasing")
    elif n_knots < 2:
        raise ValueError(f"bspline: n_knots must be >= 2, got {n_knots}")
    if degree < 0:
        raise ValueError(f"bspline: degree must be >= 0, got {degree}")
    knot_placement = str(knot_placement).lower()
    if knot_placement not in _PLACEMENTS:
        raise ValueError(
            f"bspline: knot_placement must be 'uniform' or 'quantile', got {knot_placement!r}"
        )
    extrapolation = str(extrapolation).lower()
    if extrapolation not in _EXTRAPOLATIONS:
        raise ValueError(
            f"bspline: extrapolation must be one of {_EXTRAPOLATIONS}, got {extrapolation!r}"
        )
    return {
        "knots": kn,
        "n_knots": int(n_knots),
        "degree": int(degree),
        "knot_placement": knot_placement,
        "extrapolation": extrapolation,
        "include_bias": bool(include_bias),
    }


def bspline(
    x: pl.Expr | str,
    n_knots: int = 5,
    degree: int = 3,
    *,
    knots: Sequence[float] | None = None,
    knot_placement: Literal["uniform", "quantile"] = "uniform",
    extrapolation: Literal["constant", "linear", "continue", "periodic", "error"] = "constant",
    include_bias: bool = True,
) -> pl.Expr:
    """B-spline basis, as scikit-learn ``SplineTransformer`` (one feature).

    Parameters
    ----------
    x : pl.Expr or str
        The variable.
    n_knots : int, default 5
        Number of base knots placed on the data (ignored with ``knots``).
    degree : int, default 3
        Polynomial degree.
    knots : sequence of float, optional
        Explicit base knots (strictly increasing, at least 2), e.g. the
        :func:`bspline_knots` of the training data to evaluate new data.
    knot_placement : {"uniform", "quantile"}, default "uniform"
        Equally spaced from min to max, or at equally spaced quantiles.
    extrapolation : {"constant", "linear", "continue", "periodic", "error"}
        Behaviour outside the base knots (sklearn ``extrapolation``).
    include_bias : bool, default True
        Keep the last spline. Drop it (``False``) when the model has an
        intercept: the full basis sums to one.

    Returns
    -------
    pl.Expr
        Struct with fields ``x_sp_0``, ``x_sp_1``, ... (sklearn's column order):
        ``n_knots + degree - 1`` columns (``n_knots - 1`` periodic), one fewer
        without the bias column.

    Notes
    -----
    This is sklearn's ``SplineTransformer``, not R's ``splines::bs`` (whose knot
    and boundary conventions differ). Validated against scikit-learn 1.9.

    Examples
    --------
    >>> df.select(ps.bspline("x", n_knots=6, degree=3, include_bias=False).struct.unnest())
    """
    kwargs = _bspline_kwargs(knots, n_knots, degree, knot_placement, extrapolation, include_bias)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_bspline",
        args=[_as_expr(x).cast(pl.Float64)],
        kwargs={"name": _basis_name(_as_expr(x))} | kwargs,
        is_elementwise=knots is not None,
    )


def bspline_knots(
    x: pl.Expr | str,
    n_knots: int = 5,
    *,
    knot_placement: Literal["uniform", "quantile"] = "uniform",
) -> pl.Expr:
    """Base knots :func:`bspline` places on the data.

    Parameters
    ----------
    x : pl.Expr or str
        The variable (non-finite values ignored).
    n_knots : int, default 5
    knot_placement : {"uniform", "quantile"}, default "uniform"

    Returns
    -------
    pl.Expr
        ``List(Float64)`` of base knots, one value per group (an aggregation).

    Examples
    --------
    >>> train.select(ps.bspline_knots("x", 6).alias("knots"))
    """
    kwargs = _bspline_kwargs(None, n_knots, 3, knot_placement, "constant", True)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_bspline_knots",
        args=[_as_expr(x).cast(pl.Float64)],
        kwargs=kwargs,
        returns_scalar=True,
    )


def rcs_restate(
    knots: Sequence[float],
    coefficients: Sequence[float],
    intercept: float = 0.0,
    norm: Literal[0, 1, 2] = 2,
) -> dict:
    """Restate a fitted restricted cubic spline in truncated-power form.

    As ``Hmisc::rcspline.restate``: the fitted function of an ``rcs`` term is
    ``intercept + linear * x + sum_j cubic[j] * (x - knots[j])_+^3`` with one
    cubic coefficient per knot (the last two implied by the linearity
    constraints).

    Parameters
    ----------
    knots : sequence of float
        The spline's knots (e.g. from :func:`rcs_knots`).
    coefficients : sequence of float
        The ``len(knots) - 1`` fitted coefficients of the basis columns
        ``x, x', x'', ...``.
    intercept : float, default 0.0
    norm : {0, 1, 2}, default 2
        The normalisation the basis was built with.

    Returns
    -------
    dict
        ``intercept``, ``linear``, ``knots``, ``cubic``.

    Examples
    --------
    >>> ps.rcs_restate([1.0, 2.0, 3.0, 4.0], [0.5, 0.2, -0.1], intercept=1.0)
    """
    from polars_statistics._polars_statistics import (  # type: ignore[attr-defined]
        _rcs_restate,
    )

    out = _rcs_restate(
        [float(k) for k in knots], [float(c) for c in coefficients], float(intercept), int(norm)
    )
    return dict(out)
