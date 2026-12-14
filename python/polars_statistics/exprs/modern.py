"""Modern statistical test expressions (distribution comparison)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def _to_expr(x: pl.Expr | str) -> pl.Expr:
    """Convert string column name to expression."""
    if isinstance(x, str):
        return pl.col(x)
    return x


def energy_distance(
    x: pl.Expr | str,
    y: pl.Expr | str,
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr:
    """Energy Distance test for comparing distributions.

    A permutation test based on the energy distance statistic, which measures
    the distance between two distributions. It is capable of detecting
    differences in location, scale, and shape.

    Parameters
    ----------
    x : pl.Expr
        First sample.
    y : pl.Expr
        Second sample.
    n_permutations : int, default 999
        Number of permutations.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' and 'p_value'.

    References
    ----------
    Szekely, G.J. and Rizzo, M.L. (2004) "Testing for Equal Distributions in
    High Dimension"
    """
    x_clean = _to_expr(x).cast(pl.Float64)
    y_clean = _to_expr(y).cast(pl.Float64)

    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_energy_distance",
        args=[
            x_clean,
            y_clean,
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
        ],
        returns_scalar=True,
    )


def energy_distance_nd(
    x_cols: list,
    y_cols: list,
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr:
    """Multi-dimensional Energy Distance test for comparing multivariate distributions.

    A permutation test based on the energy distance statistic generalised to d-dimensional
    observations. Each observation is represented by d feature columns (one per dimension).
    The test detects differences in location, scale, and shape between two multivariate samples.

    Parameters
    ----------
    x_cols : list of (pl.Expr or str)
        Feature columns for sample X. Length must equal len(y_cols) (the dimension d).
    y_cols : list of (pl.Expr or str)
        Feature columns for sample Y. Must be the same length as x_cols.
    n_permutations : int, default 999
        Number of permutations for the permutation test.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' and 'p_value'.

    Raises
    ------
    ValueError
        If len(x_cols) != len(y_cols).

    References
    ----------
    Szekely, G.J. and Rizzo, M.L. (2004) "Testing for Equal Distributions in High Dimension"

    Examples
    --------
    >>> import polars as pl
    >>> from polars_statistics.exprs.modern import energy_distance_nd
    >>> df = pl.DataFrame({
    ...     "x1": [0.0, 0.1, -0.1], "x2": [0.0, -0.1, 0.1],
    ...     "y1": [3.0, 3.1, 2.9],  "y2": [3.0, 2.9, 3.1],
    ... })
    >>> result = df.select(energy_distance_nd(["x1", "x2"], ["y1", "y2"], seed=42))
    """
    if len(x_cols) != len(y_cols):
        raise ValueError(
            f"x_cols and y_cols must have the same length (dimension d), "
            f"got len(x_cols)={len(x_cols)} and len(y_cols)={len(y_cols)}"
        )
    if len(x_cols) == 0:
        raise ValueError(
            "x_cols and y_cols must contain at least one column (dimension d >= 1); "
            "got empty column lists"
        )
    d = len(x_cols)
    x_exprs = [_to_expr(c).cast(pl.Float64) for c in x_cols]
    y_exprs = [_to_expr(c).cast(pl.Float64) for c in y_cols]

    # Apply shared finite mask across all x columns, and separately across all y columns,
    # so that rows stay aligned within each sample (pitfall 1: per-column filtering skews rows).
    x_mask = pl.all_horizontal([col.is_finite() for col in x_exprs])
    y_mask = pl.all_horizontal([col.is_finite() for col in y_exprs])
    x_clean = [col.filter(x_mask) for col in x_exprs]
    y_clean = [col.filter(y_mask) for col in y_exprs]

    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_energy_distance_nd",
        args=[
            pl.lit(d, dtype=pl.UInt32),
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
            *x_clean,
            *y_clean,
        ],
        returns_scalar=True,
    )


_MMD_KERNELS = ("gaussian", "laplacian", "linear", "polynomial")


def _mmd_kernel_args(
    kernel: str,
    bandwidth: float | str,
    degree: int,
    scale: float,
    offset: float,
) -> list[pl.Expr]:
    """Validate the MMD kernel options and build their literal plugin inputs."""
    if kernel not in _MMD_KERNELS:
        raise ValueError(f"kernel must be one of {_MMD_KERNELS}, got {kernel!r}")
    if isinstance(bandwidth, str):
        if bandwidth != "median":
            raise ValueError(f"bandwidth must be 'median' or a positive number, got {bandwidth!r}")
        bw_lit = pl.lit(None, dtype=pl.Float64)
    else:
        if not (float(bandwidth) > 0.0 and float(bandwidth) != float("inf")):
            raise ValueError(f"bandwidth must be positive and finite, got {bandwidth!r}")
        bw_lit = pl.lit(float(bandwidth), dtype=pl.Float64)
    if isinstance(degree, bool) or int(degree) != degree or degree < 0:
        raise ValueError(f"degree must be a non-negative integer, got {degree!r}")
    for name, value in (("scale", scale), ("offset", offset)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite, got {value!r}")
    return [
        bw_lit,
        pl.lit(kernel, dtype=pl.Utf8),
        pl.lit(int(degree), dtype=pl.UInt32),
        pl.lit(float(scale), dtype=pl.Float64),
        pl.lit(float(offset), dtype=pl.Float64),
    ]


def mmd_test(
    x: pl.Expr | str,
    y: pl.Expr | str,
    n_permutations: int = 999,
    seed: int | None = None,
    bandwidth: float | Literal["median"] = "median",
    kernel: Literal["gaussian", "laplacian", "linear", "polynomial"] = "gaussian",
    degree: int = 2,
    scale: float = 1.0,
    offset: float = 1.0,
) -> pl.Expr:
    """Maximum Mean Discrepancy (MMD) test for comparing distributions.

    A kernel-based two-sample permutation test using the unbiased MMD^2
    statistic (Gretton et al. 2012). The default kernel is the Gaussian
    ``k(a, b) = exp(-(a - b)^2 / (2 h^2))``.

    Parameters
    ----------
    x : pl.Expr
        First sample.
    y : pl.Expr
        Second sample.
    n_permutations : int, default 999
        Number of permutations. The p-value is
        ``(1 + #{MMD^2* >= MMD^2}) / (1 + n_permutations)``.
    seed : int, optional
        Random seed for reproducibility.
    bandwidth : float or "median", default "median"
        Bandwidth ``h`` of the Gaussian and Laplacian kernels (ignored by the
        linear and polynomial kernels). ``"median"`` selects the median
        heuristic: the median absolute pairwise difference of the pooled
        sample, floored at 0.01 — R ``max(median(dist(c(x, y))), 0.01)``. A
        positive float fixes the bandwidth.

        .. versionadded:: 0.10.0
    kernel : {"gaussian", "laplacian", "linear", "polynomial"}, default "gaussian"
        Kernel function: ``"gaussian"`` ``exp(-(a - b)^2 / (2 h^2))``,
        ``"laplacian"`` ``exp(-|a - b| / h)``, ``"linear"`` ``a * b``, or
        ``"polynomial"`` ``(scale * a * b + offset)^degree``. The default keeps
        the behaviour of earlier releases.

        .. versionadded:: 0.11.0
    degree : int, default 2
        Degree of the polynomial kernel.

        .. versionadded:: 0.11.0
    scale : float, default 1.0
        Scale of the inner product in the polynomial kernel.

        .. versionadded:: 0.11.0
    offset : float, default 1.0
        Offset added to the scaled inner product in the polynomial kernel.

        .. versionadded:: 0.11.0

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' (unbiased MMD^2), 'p_value' and
        'bandwidth' (the bandwidth actually used; NaN for the linear and
        polynomial kernels). Invalid input gives NaN.

        .. versionchanged:: 0.10.0
           ``bandwidth`` is appended as the last struct field.

    Raises
    ------
    ValueError
        If ``kernel`` is unknown, ``bandwidth`` is neither ``"median"`` nor a
        positive finite number, ``degree`` is not a non-negative integer, or
        ``scale`` / ``offset`` is not finite.

    See Also
    --------
    mmd_test_nd : The multivariate MMD test.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": [0.1, 0.5, 0.9, 1.3, 1.1], "y": [1.0, 1.8, 2.1, 1.6, 2.4]})
    >>> df.select(ps.mmd_test("x", "y", seed=1).alias("r")).unnest("r")
    >>> df.select(ps.mmd_test("x", "y", bandwidth=0.5, seed=1).alias("r")).unnest("r")
    >>> df.select(ps.mmd_test("x", "y", kernel="laplacian", seed=1).alias("r")).unnest("r")

    References
    ----------
    Gretton, A. et al. (2012) "A Kernel Two-Sample Test"
    """
    kernel_args = _mmd_kernel_args(kernel, bandwidth, degree, scale, offset)

    # Nulls are dropped (unequal-length samples padded with nulls); NaN / Inf still
    # give a NaN result.
    x_clean = _to_expr(x).cast(pl.Float64).drop_nulls()
    y_clean = _to_expr(y).cast(pl.Float64).drop_nulls()

    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_mmd_test",
        args=[
            x_clean,
            y_clean,
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
            *kernel_args,
        ],
        returns_scalar=True,
    )


def mmd_test_nd(
    x_cols: list,
    y_cols: list,
    n_permutations: int = 999,
    seed: int | None = None,
    bandwidth: float | Literal["median"] = "median",
    kernel: Literal["gaussian", "laplacian", "linear", "polynomial"] = "gaussian",
    degree: int = 2,
    scale: float = 1.0,
    offset: float = 1.0,
) -> pl.Expr:
    """Multivariate Maximum Mean Discrepancy (MMD) test.

    The unbiased MMD^2 permutation test of :func:`mmd_test` on d-dimensional
    observations. Each observation is one row across d feature columns (one per
    dimension), as in :func:`energy_distance_nd`.

    Parameters
    ----------
    x_cols : list of (pl.Expr or str)
        Feature columns for sample X. Length must equal len(y_cols) (the dimension d).
    y_cols : list of (pl.Expr or str)
        Feature columns for sample Y. Must be the same length as x_cols.
    n_permutations : int, default 999
        Number of permutations.
    seed : int, optional
        Random seed for reproducibility.
    bandwidth : float or "median", default "median"
        Bandwidth ``h`` of the Gaussian and Laplacian kernels. ``"median"`` is the
        median euclidean distance between all pairs of pooled rows, floored at
        0.01 (R ``max(median(dist(rbind(X, Y))), 0.01)``).
    kernel : {"gaussian", "laplacian", "linear", "polynomial"}, default "gaussian"
        Kernel function on rows ``a``, ``b``: ``"gaussian"``
        ``exp(-||a - b||^2 / (2 h^2))``, ``"laplacian"`` ``exp(-||a - b||_1 / h)``
        (L1 distance), ``"linear"`` ``a . b``, or ``"polynomial"``
        ``(scale * a . b + offset)^degree``.
    degree : int, default 2
        Degree of the polynomial kernel.
    scale : float, default 1.0
        Scale of the inner product in the polynomial kernel.
    offset : float, default 1.0
        Offset of the polynomial kernel.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' (unbiased MMD^2), 'p_value' and 'bandwidth'
        (NaN for the linear and polynomial kernels). Invalid input (fewer than 2
        rows in a sample) gives NaN.

    Raises
    ------
    ValueError
        If len(x_cols) != len(y_cols), the lists are empty, or a kernel option is
        invalid (see :func:`mmd_test`).

    Notes
    -----
    Rows with a null or non-finite value in any column of a sample are dropped from
    that sample; the X and Y samples may have different lengths (pad with nulls).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({
    ...     "x1": [0.0, 0.1, -0.1, 0.2], "x2": [0.0, -0.1, 0.1, 0.05],
    ...     "y1": [3.0, 3.1, 2.9, 3.2],  "y2": [3.0, 2.9, 3.1, 3.05],
    ... })
    >>> df.select(ps.mmd_test_nd(["x1", "x2"], ["y1", "y2"], seed=42).alias("r")).unnest("r")

    References
    ----------
    Gretton, A. et al. (2012) "A Kernel Two-Sample Test"
    """
    if len(x_cols) != len(y_cols):
        raise ValueError(
            f"x_cols and y_cols must have the same length (dimension d), "
            f"got len(x_cols)={len(x_cols)} and len(y_cols)={len(y_cols)}"
        )
    if len(x_cols) == 0:
        raise ValueError(
            "x_cols and y_cols must contain at least one column (dimension d >= 1); "
            "got empty column lists"
        )
    kernel_args = _mmd_kernel_args(kernel, bandwidth, degree, scale, offset)
    d = len(x_cols)
    x_exprs = [_to_expr(c).cast(pl.Float64) for c in x_cols]
    y_exprs = [_to_expr(c).cast(pl.Float64) for c in y_cols]

    # One shared finite mask per sample keeps the rows aligned across its columns.
    x_mask = pl.all_horizontal([col.is_finite() for col in x_exprs])
    y_mask = pl.all_horizontal([col.is_finite() for col in y_exprs])
    x_clean = [col.filter(x_mask) for col in x_exprs]
    y_clean = [col.filter(y_mask) for col in y_exprs]

    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_mmd_test_nd",
        args=[
            pl.lit(d, dtype=pl.UInt32),
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
            *kernel_args,
            *x_clean,
            *y_clean,
        ],
        returns_scalar=True,
    )


def _check_wasserstein_p(p: float) -> float:
    if isinstance(p, bool) or not (math.isfinite(float(p)) and float(p) >= 1.0):
        raise ValueError(f"p must be a finite number >= 1, got {p!r}")
    return float(p)


def wasserstein_distance(
    x: pl.Expr | str,
    y: pl.Expr | str,
    p: float = 1.0,
) -> pl.Expr:
    """p-Wasserstein distance between two samples.

    The p-th Wasserstein (earth mover's) distance between the empirical
    distributions of ``x`` and ``y``,
    ``W_p = (integral_0^1 |F^-1(u) - G^-1(u)|^p du)^(1/p)``. With ``p=1`` it is the
    area between the two empirical CDFs.

    Parameters
    ----------
    x : pl.Expr or str
        First sample. Nulls are dropped, so samples of different lengths can be
        padded with nulls.
    y : pl.Expr or str
        Second sample.
    p : float, default 1.0
        Order of the distance, ``p >= 1``.

    Returns
    -------
    pl.Expr
        Struct containing 'distance' (f64). Invalid input (an empty sample or a
        NaN / infinite value) gives NaN.

    Raises
    ------
    ValueError
        If ``p`` is not a finite number >= 1.

    See Also
    --------
    wasserstein_test : Permutation test on the same distance.

    Notes
    -----
    Matches R ``transport::wasserstein1d(x, y, p = p)`` and, for ``p=1``,
    ``scipy.stats.wasserstein_distance``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"x": [0.0, 1.0, 3.0], "y": [5.0, 6.0, 8.0]})
    >>> df.select(ps.wasserstein_distance("x", "y").alias("r")).unnest("r")  # 5.0
    """
    p = _check_wasserstein_p(p)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_wasserstein_distance",
        args=[
            _to_expr(x).cast(pl.Float64).drop_nulls(),
            _to_expr(y).cast(pl.Float64).drop_nulls(),
            pl.lit(p, dtype=pl.Float64),
        ],
        returns_scalar=True,
    )


def wasserstein_test(
    x: pl.Expr | str,
    y: pl.Expr | str,
    p: float = 1.0,
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr:
    """Two-sample permutation test on the p-Wasserstein distance.

    Computes :func:`wasserstein_distance`, a scale-free version normalised by
    the reference sample ``x``, and a permutation p-value for the hypothesis
    that both samples come from the same distribution.

    Parameters
    ----------
    x : pl.Expr or str
        Reference sample. Nulls are dropped.
    y : pl.Expr or str
        Current sample. Nulls are dropped.
    p : float, default 1.0
        Order of the distance, ``p >= 1``.
    n_permutations : int, default 999
        Number of random relabellings of the pooled sample. ``0`` skips the test
        (``p_value`` is NaN).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'distance' (``W_p``), 'distance_normed'
        (``W_p / max(sd(x), 0.001)`` with the population SD of ``x``, evidently's
        normed Wasserstein drift score) and 'p_value'
        (``(1 + #{W_p* >= W_p}) / (1 + n_permutations)``). Invalid input gives NaN.

    Raises
    ------
    ValueError
        If ``p`` is not a finite number >= 1 or ``n_permutations`` is negative.

    See Also
    --------
    wasserstein_distance : The distance alone.

    Notes
    -----
    ``distance`` matches R ``transport::wasserstein1d``; the p-value is a
    Monte-Carlo permutation p-value (its value depends on ``seed``), comparable to
    ``twosamples::wass_test`` for ``p=1``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"x": [0.1, 0.5, 0.9, 1.3, 1.1], "y": [1.0, 1.8, 2.1, 1.6, 2.4]})
    >>> df.select(ps.wasserstein_test("x", "y", seed=1).alias("r")).unnest("r")
    """
    p = _check_wasserstein_p(p)
    if n_permutations < 0:
        raise ValueError(f"n_permutations must be >= 0, got {n_permutations!r}")
    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_wasserstein_test",
        args=[
            _to_expr(x).cast(pl.Float64).drop_nulls(),
            _to_expr(y).cast(pl.Float64).drop_nulls(),
            pl.lit(p, dtype=pl.Float64),
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
        ],
        returns_scalar=True,
    )
