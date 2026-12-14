"""Correlation test expressions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def pearson(
    x: pl.Expr | str,
    y: pl.Expr | str,
    conf_level: float | None = 0.95,
) -> pl.Expr:
    """
    Compute Pearson correlation coefficient with hypothesis test.

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    conf_level : float, optional, default 0.95
        Confidence level for the confidence interval.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate, statistic, p_value,
        ci_lower, ci_upper, n}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.2, 5.1],
    ... })
    >>>
    >>> df.select(ps.pearson("x", "y"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    # Both must be finite for correlation
    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    conf_lit = pl.lit(conf_level, dtype=pl.Float64) if conf_level is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_pearson",
        args=[x_clean, y_clean, conf_lit],
        returns_scalar=True,
    )


def spearman(
    x: pl.Expr | str,
    y: pl.Expr | str,
    conf_level: float | None = 0.95,
) -> pl.Expr:
    """
    Compute Spearman rank correlation coefficient with hypothesis test.

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    conf_level : float, optional, default 0.95
        Confidence level for the confidence interval.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate, statistic, p_value,
        ci_lower, ci_upper, n}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.2, 5.1],
    ... })
    >>>
    >>> df.select(ps.spearman("x", "y"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    conf_lit = pl.lit(conf_level, dtype=pl.Float64) if conf_level is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_spearman",
        args=[x_clean, y_clean, conf_lit],
        returns_scalar=True,
    )


def kendall(
    x: pl.Expr | str,
    y: pl.Expr | str,
    variant: Literal["a", "b", "c"] = "b",
) -> pl.Expr:
    """
    Compute Kendall's tau correlation coefficient with hypothesis test.

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    variant : {"a", "b", "c"}, default "b"
        Which variant of Kendall's tau to compute:
        - "a": Tau-a (unadjusted for ties)
        - "b": Tau-b (adjusted for ties, most common)
        - "c": Tau-c (Stuart's tau-c, for rectangular tables)

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate, statistic, p_value,
        ci_lower, ci_upper, n}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.2, 5.1],
    ... })
    >>>
    >>> df.select(ps.kendall("x", "y", variant="b"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_kendall",
        args=[
            x_clean,
            y_clean,
            pl.lit(variant, dtype=pl.String),
        ],
        returns_scalar=True,
    )


def distance_cor(
    x: pl.Expr | str,
    y: pl.Expr | str,
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr:
    """
    Compute distance correlation with permutation test.

    Distance correlation measures both linear and nonlinear association
    between two random variables. It is zero if and only if the variables
    are independent.

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    n_permutations : int, default 999
        Number of permutations for the significance test. ``0`` computes only
        the coefficients; ``p_value`` is then 1.0, which is not a test result.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64, statistic: f64, p_value: f64,
        ci_lower: f64, ci_upper: f64, n: u32, dcov: f64, dvar_x: f64, dvar_y: f64},
        as R ``energy::dcor.test(x, y, R = n_permutations)``.

        ``estimate`` is the distance correlation dCor and ``statistic`` is
        ``n * dcov**2``. ``dcov``, ``dvar_x`` and ``dvar_y`` (added in 0.11.0) are
        the V-statistic distance covariance and distance variances of x and y
        (square roots, as R ``energy::dcov(x, y)``, ``dcov(x, x)``, ``dcov(y, y)``),
        with ``estimate = dcov / sqrt(dvar_x * dvar_y)``.

        ``p_value`` is the permutation p-value ``(1 + #{T* >= T}) / (1 +
        n_permutations)``. With ``n_permutations=0`` no permutation is drawn and
        ``p_value`` is exactly 1.0: it is a placeholder, not a test result.
        ``ci_lower`` and ``ci_upper`` are always NaN placeholders (no confidence
        interval is computed for dCor). On error all floats are NaN and ``n`` is 0.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.0, 4.0, 9.0, 16.0, 25.0],  # nonlinear relationship
    ... })
    >>>
    >>> df.select(ps.distance_cor("x", "y"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    seed_lit = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_distance_cor",
        args=[
            x_clean,
            y_clean,
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_lit,
        ],
        returns_scalar=True,
    )


def partial_cor(
    x: pl.Expr | str,
    y: pl.Expr | str,
    covariates: list[pl.Expr | str],
) -> pl.Expr:
    """
    Compute partial correlation controlling for covariates.

    Measures the association between x and y after removing the linear
    effects of the covariates from both variables.

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    covariates : list of pl.Expr or str
        List of covariate expressions or column names to control for.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate, statistic, p_value, n}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.2, 5.1],
    ...     "z": [0.5, 1.0, 1.5, 2.0, 2.5],
    ... })
    >>>
    >>> # Correlation between x and y, controlling for z
    >>> df.select(ps.partial_cor("x", "y", ["z"]))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    # Convert string covariates to expressions
    cov_exprs = []
    for cov in covariates:
        if isinstance(cov, str):
            cov_exprs.append(pl.col(cov))
        else:
            cov_exprs.append(cov)

    # Build the args list
    args = [
        x.filter(x.is_finite() & y.is_finite()),
        y.filter(x.is_finite() & y.is_finite()),
        pl.lit(len(cov_exprs), dtype=pl.UInt32),
    ]
    args.extend([cov.filter(x.is_finite() & y.is_finite()) for cov in cov_exprs])

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_partial_cor",
        args=args,
        returns_scalar=True,
    )


def semi_partial_cor(
    x: pl.Expr | str,
    y: pl.Expr | str,
    covariates: list[pl.Expr | str],
) -> pl.Expr:
    """
    Compute semi-partial (part) correlation.

    Measures the association between x and y after removing the linear
    effects of the covariates from y only (keeping x unchanged). With several
    covariates, y is residualized on all of them jointly, as R
    ``ppcor::spcor.test`` (since 0.10.0; previously one covariate at a time).

    Parameters
    ----------
    x : pl.Expr or str
        First variable expression or column name.
    y : pl.Expr or str
        Second variable expression or column name.
    covariates : list of pl.Expr or str
        List of covariate expressions or column names to control for (in y).

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate, statistic, p_value, n}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.2, 5.1],
    ...     "z": [0.5, 1.0, 1.5, 2.0, 2.5],
    ... })
    >>>
    >>> # Semi-partial correlation: control for z in y only
    >>> df.select(ps.semi_partial_cor("x", "y", ["z"]))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    cov_exprs = []
    for cov in covariates:
        if isinstance(cov, str):
            cov_exprs.append(pl.col(cov))
        else:
            cov_exprs.append(cov)

    args = [
        x.filter(x.is_finite() & y.is_finite()),
        y.filter(x.is_finite() & y.is_finite()),
        pl.lit(len(cov_exprs), dtype=pl.UInt32),
    ]
    args.extend([cov.filter(x.is_finite() & y.is_finite()) for cov in cov_exprs])

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_semi_partial_cor",
        args=args,
        returns_scalar=True,
    )


def icc(
    *rater_cols: pl.Expr | str,
    icc_type: Literal["icc1", "icc2", "icc3", "icc1k", "icc2k", "icc3k"] = "icc2",
) -> pl.Expr:
    """
    Compute Intraclass Correlation Coefficient (ICC).

    Each positional argument is one rater column; rows are subjects.
    A shared finite mask is applied across all rater columns so that
    row alignment is preserved (rows where ANY column is non-finite are
    excluded from all columns).

    Parameters
    ----------
    *rater_cols : pl.Expr or str
        One expression or column name per rater. Must supply at least 2 raters.
        Rows are subjects; each column holds that rater's scores.
    icc_type : {"icc1", "icc2", "icc3", "icc1k", "icc2k", "icc3k"}, default "icc2"
        Type of ICC to compute:
        - "icc1":  One-way random effects, single rater
        - "icc2":  Two-way random effects, single rater (default)
        - "icc3":  Two-way mixed effects, single rater
        - "icc1k": One-way random effects, average of k raters
        - "icc2k": Two-way random effects, average of k raters
        - "icc3k": Two-way mixed effects, average of k raters

    Returns
    -------
    pl.Expr
        Expression returning struct{icc, f_value, df1, df2, p_value,
        ci_lower, ci_upper, n_subjects, n_raters}.
        ``ci_lower``/``ci_upper`` follow R ``psych::ICC``: for ICC(2,1) and
        ICC(2,k) the Shrout-Fleiss / McGraw-Wong interval with Satterthwaite
        degrees of freedom (since 0.10.0).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "rater1": [1.0, 2.0, 3.0, 4.0],
    ...     "rater2": [1.1, 2.2, 2.9, 4.1],
    ...     "rater3": [0.9, 1.9, 3.1, 3.9],
    ... })
    >>>
    >>> df.select(ps.icc("rater1", "rater2", "rater3", icc_type="icc2"))
    """
    rater_exprs = [pl.col(c) if isinstance(c, str) else c for c in rater_cols]

    if not rater_exprs:
        # Zero raters: pass a dummy column so Rust can return the NaN error struct.
        return register_plugin_function(
            plugin_path=LIB,
            function_name="pl_icc",
            args=[
                pl.lit(0, dtype=pl.UInt32),
                pl.lit(icc_type, dtype=pl.String),
            ],
            returns_scalar=True,
        )

    # Build a shared finite mask so all columns lose the same rows (row alignment).
    mask = pl.all_horizontal([col.is_finite() for col in rater_exprs])
    clean_cols = [col.filter(mask) for col in rater_exprs]

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_icc",
        args=[
            pl.lit(len(rater_cols), dtype=pl.UInt32),
            pl.lit(icc_type, dtype=pl.String),
            *clean_cols,
        ],
        returns_scalar=True,
    )
