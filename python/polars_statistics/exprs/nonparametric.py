"""Non-parametric statistical tests as Polars expressions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def mann_whitney_u(
    x: pl.Expr | str,
    y: pl.Expr | str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    continuity_correction: bool = True,
    exact: bool = False,
    conf_level: float | None = None,
    mu: float | None = None,
) -> pl.Expr:
    """
    Perform Mann-Whitney U test (Wilcoxon rank-sum test).

    A non-parametric test for testing whether two independent samples
    were drawn from the same distribution.

    Parameters
    ----------
    x : pl.Expr or str
        First sample expression or column name.
    y : pl.Expr or str
        Second sample expression or column name.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative hypothesis direction.
    continuity_correction : bool, default True
        Whether to apply continuity correction for the normal approximation.
    exact : bool, default False
        Whether to use exact method (only for small samples).
    conf_level : float, optional
        Confidence level for the Hodges-Lehmann estimator confidence interval.
    mu : float, optional
        Hypothesized location shift under null hypothesis.

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64, estimate: f64,
        ci_lower: f64, ci_upper: f64}. `estimate` is the Hodges-Lehmann estimate of
        the location shift (difference in medians); `estimate`/`ci_lower`/`ci_upper`
        are NaN unless `conf_level` is given, matching R's `wilcox.test`, which only
        reports `estimate`/`conf.int` when `conf.int = TRUE`. A one-sided
        `alternative` ("less"/"greater") may give an infinite bound. Values match
        R `wilcox.test(..., conf.int = TRUE)`.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [2.0, 4.0, 6.0, 8.0, 10.0],
    ... })
    >>>
    >>> df.select(ps.mann_whitney_u("x", "y"))
    >>> df.select(ps.mann_whitney_u("x", "y", conf_level=0.95))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite())
    y_clean = y.filter(y.is_finite())

    conf_level_expr = pl.lit(conf_level, dtype=pl.Float64) if conf_level is not None else pl.lit(None, dtype=pl.Float64)
    mu_expr = pl.lit(mu, dtype=pl.Float64) if mu is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_mann_whitney_u",
        args=[
            x_clean,
            y_clean,
            pl.lit(alternative, dtype=pl.String),
            pl.lit(continuity_correction, dtype=pl.Boolean),
            pl.lit(exact, dtype=pl.Boolean),
            conf_level_expr,
            mu_expr,
        ],
        returns_scalar=True,
    )


def wilcoxon_signed_rank(
    x: pl.Expr | str,
    y: pl.Expr | str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    continuity_correction: bool = True,
    exact: bool = False,
    conf_level: float | None = None,
    mu: float | None = None,
) -> pl.Expr:
    """
    Perform Wilcoxon signed-rank test.

    A non-parametric test for paired samples, testing whether
    paired differences come from a symmetric distribution around zero.

    Parameters
    ----------
    x : pl.Expr or str
        First sample expression or column name.
    y : pl.Expr or str
        Second sample expression or column name.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative hypothesis direction.
    continuity_correction : bool, default True
        Whether to apply continuity correction for the normal approximation.
    exact : bool, default False
        Whether to use exact method (only for small samples).
    conf_level : float, optional
        Confidence level for the pseudomedian confidence interval.
    mu : float, optional
        Hypothesized location under null hypothesis.

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64, estimate: f64,
        ci_lower: f64, ci_upper: f64}. `estimate` is the Hodges-Lehmann pseudo-median
        of x - y; `estimate`/`ci_lower`/`ci_upper` are NaN unless `conf_level` is
        given, matching R's `wilcox.test`, which only reports `estimate`/`conf.int`
        when `conf.int = TRUE`. A one-sided `alternative` ("less"/"greater") may
        give an infinite bound. Values match R `wilcox.test(..., conf.int = TRUE)`.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [1.2, 2.1, 2.9, 4.3, 4.8],
    ... })
    >>>
    >>> df.select(ps.wilcoxon_signed_rank("x", "y"))
    >>> df.select(ps.wilcoxon_signed_rank("x", "y", conf_level=0.95))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    conf_level_expr = pl.lit(conf_level, dtype=pl.Float64) if conf_level is not None else pl.lit(None, dtype=pl.Float64)
    mu_expr = pl.lit(mu, dtype=pl.Float64) if mu is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_wilcoxon_signed_rank",
        args=[
            x_clean,
            y_clean,
            pl.lit(alternative, dtype=pl.String),
            pl.lit(continuity_correction, dtype=pl.Boolean),
            pl.lit(exact, dtype=pl.Boolean),
            conf_level_expr,
            mu_expr,
        ],
        returns_scalar=True,
    )


def kruskal_wallis(
    *groups: pl.Expr | str,
) -> pl.Expr:
    """
    Perform Kruskal-Wallis H test.

    A non-parametric test for testing whether samples from two or more
    groups originate from the same distribution.

    Parameters
    ----------
    *groups : pl.Expr or str
        Two or more sample expressions or column names.

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64, df: f64}, as R
        ``kruskal.test``: the tie-corrected H statistic, its chi-square p-value and
        ``df = k - 1`` for k groups (``df`` added in 0.11.0). All NaN on error.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "group1": [1.0, 2.0, 3.0],
    ...     "group2": [4.0, 5.0, 6.0],
    ...     "group3": [7.0, 8.0, 9.0],
    ... })
    >>>
    >>> df.select(ps.kruskal_wallis("group1", "group2", "group3"))
    """
    cleaned_groups = []
    for g in groups:
        if isinstance(g, str):
            g = pl.col(g)
        cleaned_groups.append(g.filter(g.is_finite()))

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_kruskal_wallis",
        args=cleaned_groups,
        returns_scalar=True,
    )


def brunner_munzel(
    x: pl.Expr | str,
    y: pl.Expr | str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float | None = None,
) -> pl.Expr:
    """
    Perform Brunner-Munzel test for stochastic equality.

    A robust non-parametric test for comparing two independent samples
    that doesn't assume equal variances or shape of distributions.
    Tests whether P(X < Y) = 0.5.

    Parameters
    ----------
    x : pl.Expr or str
        First sample expression or column name.
    y : pl.Expr or str
        Second sample expression or column name.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative hypothesis direction.
    alpha : float, optional
        Significance level for the confidence interval. ``None`` (default)
        computes no interval (``ci_lower``/``ci_upper`` are NaN).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64, df: f64,
        estimate: f64, ci_lower: f64, ci_upper: f64}, as R
        ``lawstat::brunner.munzel.test(x, y, alternative, alpha)``.

        ``df`` is the Welch-Satterthwaite degrees of freedom, ``estimate`` is
        P(X < Y) + 0.5 P(X = Y), and ``ci_lower``/``ci_upper`` bound the two-sided
        ``1 - alpha`` confidence interval for ``estimate`` (two-sided for every
        ``alternative``, as upstream). The last four fields were added in 0.11.0
        (names as the ``BrunnerMunzel`` class, whose ``conf_int`` is split into
        ``ci_lower``/``ci_upper``). All NaN on error.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [2.0, 4.0, 6.0, 8.0, 10.0],
    ... })
    >>>
    >>> df.select(ps.brunner_munzel("x", "y"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite())
    y_clean = y.filter(y.is_finite())

    alpha_expr = pl.lit(alpha, dtype=pl.Float64) if alpha is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_brunner_munzel",
        args=[
            x_clean,
            y_clean,
            pl.lit(alternative, dtype=pl.String),
            alpha_expr,
        ],
        returns_scalar=True,
    )


def rank_biserial(
    x: pl.Expr | str,
    y: pl.Expr | str,
    mu: float | None = None,
) -> pl.Expr:
    """
    Compute the rank-biserial correlation effect size for the Mann-Whitney U test.

    Parameters
    ----------
    x : pl.Expr or str
        First sample expression or column name.
    y : pl.Expr or str
        Second sample expression or column name.
    mu : float, optional
        Location shift applied to ``y`` under the null hypothesis, exactly as
        in :func:`mann_whitney_u`.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64}.

    Notes
    -----
    ``r = 1 - 2 * U1 / (n1 * n2)``, where ``U1`` is the Mann-Whitney U
    statistic of ``x`` (:attr:`MannWhitneyU.statistic`, or
    ``ps.mann_whitney_u(...).struct.field("statistic")``). ``r > 0`` when
    ``y`` tends to be larger than ``x``; R's ``effectsize::rank_biserial``
    reports the opposite sign. Non-finite values are dropped by this builder
    (the :class:`MannWhitneyU` class instead ranks +/-Inf like R). This
    expression is O(n1 * n2) time with O(1) memory, the same complexity as
    the Mann-Whitney U statistic itself.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "y": [2.0, 4.0, 6.0, 8.0, 10.0],
    ... })
    >>>
    >>> df.select(ps.rank_biserial("x", "y"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite())
    y_clean = y.filter(y.is_finite())

    mu_expr = pl.lit(mu, dtype=pl.Float64) if mu is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_rank_biserial",
        args=[x_clean, y_clean, mu_expr],
        returns_scalar=True,
    )


def matched_pairs_rank_biserial(
    x: pl.Expr | str,
    y: pl.Expr | str,
    mu: float | None = None,
) -> pl.Expr:
    """
    Compute the matched-pairs rank-biserial correlation effect size for the
    Wilcoxon signed-rank test.

    Parameters
    ----------
    x : pl.Expr or str
        First sample (before) expression or column name.
    y : pl.Expr or str
        Second sample (after) expression or column name.
    mu : float, optional
        Hypothesized location under the null hypothesis, exactly as in
        :func:`wilcoxon_signed_rank`.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64}.

    Notes
    -----
    ``r = (T- - T+) / (T+ + T-)``, the sums of signed ranks of
    ``|x - y - mu|`` for positive / negative differences (zero differences
    dropped). ``r > 0`` when ``y`` tends to be larger than ``x``; R's
    ``effectsize::rank_biserial(x, y, paired = TRUE)`` reports the opposite
    sign. Returns NaN when every difference is zero or lengths are unequal.
    Both columns must be finite in the same rows (jointly filtered).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "before": [1.0, 2.0, 3.0, 4.0, 5.0],
    ...     "after": [1.5, 2.8, 3.2, 4.5, 5.1],
    ... })
    >>>
    >>> df.select(ps.matched_pairs_rank_biserial("before", "after"))
    """
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(y, str):
        y = pl.col(y)

    x_clean = x.filter(x.is_finite() & y.is_finite())
    y_clean = y.filter(x.is_finite() & y.is_finite())

    mu_expr = pl.lit(mu, dtype=pl.Float64) if mu is not None else pl.lit(None, dtype=pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_matched_pairs_rank_biserial",
        args=[x_clean, y_clean, mu_expr],
        returns_scalar=True,
    )


def rank_biserial_from_u(
    u1: float,
    n1: int,
    n2: int,
) -> pl.Expr:
    """
    Compute the rank-biserial correlation directly from a Mann-Whitney U statistic.

    Parameters
    ----------
    u1 : float
        The Mann-Whitney U statistic of the first sample (R's ``W``):
        :attr:`MannWhitneyU.statistic`, or
        ``ps.mann_whitney_u(...).struct.field("statistic")``.
    n1 : int
        Size of the first sample.
    n2 : int
        Size of the second sample.

    Returns
    -------
    pl.Expr
        Expression returning struct{estimate: f64}.

    Notes
    -----
    ``r = 1 - 2 * u1 / (n1 * n2)``; returns NaN when ``n1 * n2 == 0``. Same
    sign convention as :func:`rank_biserial`: positive when the second
    sample tends to be larger (R's ``effectsize::rank_biserial`` uses the
    opposite sign).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> from polars_statistics import MannWhitneyU
    >>> import numpy as np
    >>>
    >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    >>> y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    >>> u1 = MannWhitneyU().fit(x, y).statistic
    >>> pl.select(ps.rank_biserial_from_u(u1, 5, 5))
    """
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_rank_biserial_from_u",
        args=[
            pl.lit(u1, dtype=pl.Float64),
            pl.lit(n1, dtype=pl.UInt32),
            pl.lit(n2, dtype=pl.UInt32),
        ],
        returns_scalar=True,
    )


def _drop_nan(x: pl.Expr | str) -> pl.Expr:
    """Cast to Float64 and drop null / NaN values (``+-Inf`` is kept)."""
    if isinstance(x, str):
        x = pl.col(x)
    x = x.cast(pl.Float64)
    return x.filter(x.is_not_nan())


def ks_test_2sample(
    x: pl.Expr | str,
    y: pl.Expr | str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    exact: bool | None = None,
) -> pl.Expr:
    """
    Two-sample Kolmogorov-Smirnov test.

    Tests whether ``x`` and ``y`` come from the same continuous distribution,
    matching R's ``ks.test(x, y, alternative = , exact = )``. Works with
    ``group_by`` and ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        First sample.
    y : pl.Expr or str
        Second sample.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        ``"two-sided"`` uses ``D = max |F_x - F_y|``; ``"greater"``
        ``D+ = max (F_x - F_y)`` (the CDF of ``x`` lies above that of ``y``);
        ``"less"`` ``D- = max (F_y - F_x)``.
    exact : bool, optional
        ``True`` computes the exact p-value (R's ``psmirnov``; with ties, the
        exact conditional distribution as R >= 4.2), ``False`` the asymptotic
        one. ``None`` (default) is exact when ``n_x * n_y < 10000``, as R.

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64,
        exact: bool} (``exact`` tells which p-value was computed).

    Notes
    -----
    Null and NaN values are dropped; ``+-Inf`` ranks as an extreme value.
    An empty sample gives NaN statistic / p-value and a null ``exact``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": [0.1, 0.4, 0.9, 1.3, 1.6], "y": [0.8, 1.5, 1.9, 2.2, 2.7]})
    >>> df.select(ps.ks_test_2sample("x", "y").alias("ks")).unnest("ks")
    """
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_ks_test_2sample",
        args=[
            _drop_nan(x),
            _drop_nan(y),
            pl.lit(alternative, dtype=pl.String),
            pl.lit(exact, dtype=pl.Boolean),
        ],
        returns_scalar=True,
    )


def cvm_test_2sample(
    x: pl.Expr | str,
    y: pl.Expr | str,
    method: Literal["auto", "exact", "asymptotic"] = "auto",
) -> pl.Expr:
    """
    Two-sample Cramér-von Mises test.

    Tests whether ``x`` and ``y`` come from the same distribution with
    Anderson's (1962) statistic ``T`` (the statistic of
    ``scipy.stats.cramervonmises_2samp``). Works with ``group_by`` and
    ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        First sample.
    y : pl.Expr or str
        Second sample.
    method : {"auto", "exact", "asymptotic"}, default "auto"
        P-value method. ``"exact"`` is the permutation distribution of the
        statistic over all splits of the pooled sample (with ties, the exact
        distribution given the tie pattern); cost grows quickly with the
        sample sizes. ``"asymptotic"`` is the limiting Cramér-von Mises
        distribution (Csörgő and Faraway, 1996; R ``goftest::pCvM``).
        ``"auto"`` is exact when ``max(n_x, n_y) <= 20`` (scipy's rule).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64,
        exact: bool}.

    Notes
    -----
    Null and NaN values are dropped; ``+-Inf`` ranks as an extreme value.
    With ties the exact p-value is the conditional one, which differs from
    scipy's (scipy uses the no-ties distribution). An empty sample gives NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": [0.1, 0.4, 0.9, 1.3, 1.6], "y": [0.8, 1.5, 1.9, 2.2, 2.7]})
    >>> df.select(ps.cvm_test_2sample("x", "y").alias("cvm")).unnest("cvm")
    """
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError(f"method must be 'auto', 'exact' or 'asymptotic', got {method!r}")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_cvm_test_2sample",
        args=[_drop_nan(x), _drop_nan(y), pl.lit(method, dtype=pl.String)],
        returns_scalar=True,
    )


def ad_test_ksamp(
    *samples: pl.Expr | str,
    midrank: bool = True,
) -> pl.Expr:
    """
    k-sample Anderson-Darling test.

    Tests whether ``k >= 2`` samples come from the same continuous
    distribution (Scholz and Stephens, 1987), matching R's
    ``kSamples::ad.test(..., method = "asymptotic")``. Like
    :func:`kruskal_wallis`, each sample is its own column or expression.
    Works with ``group_by`` and ``over``.

    Parameters
    ----------
    *samples : pl.Expr or str
        Two or more sample expressions or column names.
    midrank : bool, default True
        ``True`` computes kSamples' version 2 (``A2akN``, midranks; for data
        with ties, and scipy's ``anderson_ksamp`` default), ``False`` version 1
        (``A2kN``).

    Returns
    -------
    pl.Expr
        Expression returning struct{ad: f64, statistic: f64, p_value: f64}:
        ``ad`` is the Anderson-Darling criterion (kSamples' ``AD``),
        ``statistic`` the standardized ``T = (AD - (k - 1)) / sigma_N``
        (kSamples' ``T.AD``, scipy's statistic) and ``p_value`` kSamples'
        asymptotic p-value.

    Notes
    -----
    The p-value is not capped to ``[0.001, 0.25]`` as scipy's is. Null and
    NaN values are dropped. With ``N = 2`` observations (or ``N = 3`` in three
    samples) ``statistic`` is NaN and ``p_value`` is 1, as kSamples. Fewer
    than two samples or an empty sample give all NaN.

    Raises
    ------
    ValueError
        If fewer than two samples are given.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "a": [0.1, 0.4, 0.9, 1.3, 1.6],
    ...     "b": [0.8, 1.5, 1.9, 2.2, 2.7],
    ...     "c": [0.3, 0.7, 1.2, 1.4, 2.0],
    ... })
    >>> df.select(ps.ad_test_ksamp("a", "b", "c").alias("ad")).unnest("ad")
    """
    if len(samples) < 2:
        raise ValueError(f"ad_test_ksamp needs at least two samples, got {len(samples)}")
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_ad_test_ksamp",
        args=[pl.lit(midrank, dtype=pl.Boolean), *[_drop_nan(s) for s in samples]],
        returns_scalar=True,
    )


def epps_singleton_test(
    x: pl.Expr | str,
    y: pl.Expr | str,
    t: list[float] | None = None,
) -> pl.Expr:
    """
    Epps-Singleton two-sample test.

    Tests whether ``x`` and ``y`` come from the same distribution by
    comparing their empirical characteristic functions (Epps and Singleton,
    1986), matching ``scipy.stats.epps_singleton_2samp``. Unlike the
    Kolmogorov-Smirnov test it also suits discrete distributions. Works with
    ``group_by`` and ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        First sample (at least 5 observations).
    y : pl.Expr or str
        Second sample (at least 5 observations).
    t : list of float, optional
        Positive points at which the characteristic functions are evaluated,
        scaled by the semi-interquartile range of the pooled sample.
        ``None`` (default) uses ``[0.4, 0.8]`` (scipy's default).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64, df: u32}:
        the statistic ``W`` (with scipy's small-sample correction when
        ``max(n_x, n_y) < 25``), its asymptotic chi-squared p-value and the
        degrees of freedom ``rank(S)`` (at most ``2 * len(t)``; a smaller
        rank means ``t`` is a poor choice for the data).

    Notes
    -----
    Null and NaN values are dropped. Fewer than 5 observations per sample,
    infinite values, a zero pooled IQR or a zero covariance matrix give NaN
    statistic / p-value and a null ``df``.

    Raises
    ------
    ValueError
        If ``t`` is empty or not all positive and finite.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "x": [0.1, 0.4, 0.9, 1.3, 1.6, 0.2, 0.8],
    ...     "y": [0.8, 1.5, 1.9, 2.2, 2.7, 1.1, 1.7],
    ... })
    >>> df.select(ps.epps_singleton_test("x", "y").alias("es")).unnest("es")
    """
    if t is None:
        t_lit = pl.lit(None, dtype=pl.List(pl.Float64))
    else:
        t = [float(v) for v in t]
        if not t or not all(0.0 < v < float("inf") for v in t):
            raise ValueError(f"t must be a non-empty list of positive finite numbers, got {t!r}")
        t_lit = pl.lit(pl.Series([t], dtype=pl.List(pl.Float64)))
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_epps_singleton_test",
        args=[_drop_nan(x), _drop_nan(y), t_lit],
        returns_scalar=True,
    )
