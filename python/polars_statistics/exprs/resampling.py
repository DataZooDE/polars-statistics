"""Percentile bootstrap confidence intervals as Polars expressions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_METHODS = ("iid", "stationary", "circular", "moving_block")


def _method_args(method: str | None, block_length: float | None) -> list[pl.Expr]:
    """Validate ``(method, block_length)`` and build the trailing plugin arguments."""
    if method is None:
        return [pl.lit(None, dtype=pl.String), pl.lit(None, dtype=pl.Float64)]
    if method not in _METHODS:
        raise ValueError(
            f"method must be one of 'iid', 'stationary', 'circular', 'moving_block', got {method!r}"
        )
    if method == "iid":
        block_length = 1.0
    elif block_length is None or not block_length >= 1:
        raise ValueError(f"block_length must be >= 1 for method={method!r}, got {block_length!r}")
    elif method != "stationary" and not float(block_length).is_integer():
        raise ValueError(
            f"block_length must be an integer for method={method!r}, got {block_length!r}"
        )
    return [pl.lit(method, dtype=pl.String), pl.lit(float(block_length), dtype=pl.Float64)]


def bootstrap_mean_ci(
    x: pl.Expr | str,
    n_bootstrap: int = 1000,
    conf_level: float = 0.95,
    block_length: float = 0,
    seed: int | None = None,
    method: Literal["iid", "stationary", "circular", "moving_block"] | None = None,
) -> pl.Expr:
    """
    Percentile bootstrap confidence interval for the mean.

    Draws ``n_bootstrap`` resamples, computes the mean on each, and reports
    the percentile interval ``[R(floor(alpha/2*B)), R(min(ceil((1-alpha/2)*B), B-1))]``
    of the sorted replicates (0-based, ``alpha = 1 - conf_level``) together
    with the bootstrap standard error (the sample SD of the replicates).

    Parameters
    ----------
    x : pl.Expr or str
        Sample expression or column name.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples.
    conf_level : float, default 0.95
        Confidence level for the percentile interval, in (0, 1).
    block_length : float, default 0
        Without ``method`` (the default), selects the resampling scheme as in
        earlier releases:

        - ``0``: IID (nonparametric) bootstrap — resamples of size n drawn
          with replacement, independently per observation.
        - ``1``: stationary bootstrap with expected block length 1.
        - ``> 1``: circular block bootstrap with that fixed block length,
          for dependent (e.g. time-series) data.

        With ``method``, the (expected) block length of that scheme: ``>= 1``
        for ``"stationary"`` (may be fractional), an integer ``>= 1`` for
        ``"circular"`` and ``"moving_block"``; ignored for ``"iid"``.
    seed : int, optional
        Random seed for reproducibility. Without one, each call draws fresh
        resamples (non-deterministic).
    method : {"iid", "stationary", "circular", "moving_block"}, optional
        Resampling scheme, chosen explicitly (upstream
        ``bootstrap_mean_ci_with_options``):

        - ``"iid"``: IID bootstrap.
        - ``"stationary"``: stationary bootstrap (Politis & Romano, 1994),
          geometric blocks with mean ``block_length``, wrapping around; R
          ``boot::tsboot(sim = "geom")``.
        - ``"circular"``: circular block bootstrap, fixed blocks wrapping
          around; R ``boot::tsboot(sim = "fixed")``.
        - ``"moving_block"``: moving (non-circular) block bootstrap
          (Kuensch, 1989).

        ``None`` keeps the ``block_length``-only mapping above, so existing
        calls give identical results.

        .. versionadded:: 0.10.0

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64, se: f64, ci_lower: f64,
        ci_upper: f64, conf_level: f64, n_bootstrap: u32}.

    Notes
    -----
    Non-finite values are dropped before resampling. For ``block_length > 0``
    this closes the gaps left by dropped values, which changes which
    observations are adjacent for block resampling.

    ``n_bootstrap < 2``, ``conf_level`` outside (0, 1), or fewer than 2 finite
    observations yield an all-NaN struct (never an exception).

    Raises
    ------
    ValueError
        If ``method`` is unknown or ``block_length`` is invalid for it.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": list(range(1, 11))})
    >>> df.select(ps.bootstrap_mean_ci("x", seed=42))
    >>> # Stationary bootstrap with expected block length 2.5
    >>> df.select(ps.bootstrap_mean_ci("x", method="stationary", block_length=2.5, seed=42))
    """
    extra = _method_args(method, block_length)
    legacy_block = int(block_length) if method is None else 0
    if isinstance(x, str):
        x = pl.col(x)
    x = x.cast(pl.Float64)

    x_clean = x.filter(x.is_finite())

    seed_lit = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_bootstrap_mean_ci",
        args=[
            x_clean,
            pl.lit(n_bootstrap, dtype=pl.UInt32),
            pl.lit(conf_level, dtype=pl.Float64),
            pl.lit(legacy_block, dtype=pl.UInt32),
            seed_lit,
            *extra,
        ],
        returns_scalar=True,
    )


def bootstrap_ci(
    x: pl.Expr | str,
    statistic: Literal["mean", "median", "std"] = "mean",
    n_bootstrap: int = 1000,
    conf_level: float = 0.95,
    seed: int | None = None,
    method: Literal["iid", "stationary", "circular", "moving_block"] = "iid",
    block_length: float | None = None,
) -> pl.Expr:
    """
    Percentile bootstrap confidence interval for a fixed statistic.

    Draws ``n_bootstrap`` resamples of size n (IID by default, or a block
    bootstrap via ``method``), evaluates ``statistic`` on each, and reports
    the percentile interval of the sorted replicates together with the
    bootstrap standard error (the sample SD of the replicates).

    Parameters
    ----------
    x : pl.Expr or str
        Sample expression or column name.
    statistic : {"mean", "median", "std"}, default "mean"
        The statistic to bootstrap. "std" is the sample standard deviation
        (denominator n - 1).
    n_bootstrap : int, default 1000
        Number of bootstrap resamples.
    conf_level : float, default 0.95
        Confidence level for the percentile interval, in (0, 1).
    seed : int, optional
        Random seed for reproducibility. Without one, each call draws fresh
        resamples (non-deterministic).
    method : {"iid", "stationary", "circular", "moving_block"}, default "iid"
        Resampling scheme (upstream ``bootstrap_ci_with_options``): IID,
        stationary (geometric blocks, R ``tsboot(sim = "geom")``), circular
        block (R ``tsboot(sim = "fixed")``) or moving block bootstrap. The
        default ``"iid"`` gives the same results as earlier releases.

        .. versionadded:: 0.10.0
    block_length : float, optional
        Required for the block schemes: the expected block length (``>= 1``)
        for ``"stationary"``, an integer block length ``>= 1`` for
        ``"circular"`` and ``"moving_block"``. Ignored for ``"iid"``.

        .. versionadded:: 0.10.0

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64, se: f64, ci_lower: f64,
        ci_upper: f64, conf_level: f64, n_bootstrap: u32}.

    Notes
    -----
    ``statistic="mean"`` is bit-identical to
    ``bootstrap_mean_ci(block_length=0)`` for the same seed (both use the
    same mean closure in the Rust backend), and to
    ``bootstrap_mean_ci(method=m, block_length=l)`` for a block scheme.

    This is a deliberate scope limit, not every bootstrap statistic: the
    upstream `anofox_statistics::bootstrap_ci` is generic over a native Rust
    closure, which cannot cross the Python FFI boundary, and calling back
    into Python from inside a Polars `#[polars_expr]` function running on a
    worker thread risks a GIL-reentrancy deadlock. Only this fixed
    ``{"mean", "median", "std"}`` dispatch is exposed; arbitrary Python
    callables are not accepted.

    Non-finite values are dropped before resampling. `n_bootstrap < 2`,
    `conf_level` outside (0, 1), or fewer than 2 finite observations yield an
    all-NaN struct (never an exception).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": list(range(1, 11))})
    >>> df.select(ps.bootstrap_ci("x", statistic="median", seed=42))
    >>> df.select(
    ...     ps.bootstrap_ci("x", statistic="median", method="moving_block", block_length=3, seed=42)
    ... )
    """
    if statistic not in ("mean", "median", "std"):
        raise ValueError(f"statistic must be 'mean', 'median', or 'std', got {statistic!r}")
    extra = _method_args(method, block_length)

    if isinstance(x, str):
        x = pl.col(x)
    x = x.cast(pl.Float64)

    x_clean = x.filter(x.is_finite())

    seed_lit = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_bootstrap_ci",
        args=[
            x_clean,
            pl.lit(statistic, dtype=pl.String),
            pl.lit(n_bootstrap, dtype=pl.UInt32),
            pl.lit(conf_level, dtype=pl.Float64),
            seed_lit,
            *extra,
        ],
        returns_scalar=True,
    )
