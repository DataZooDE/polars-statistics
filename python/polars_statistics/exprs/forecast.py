"""Forecast comparison test expressions."""

from __future__ import annotations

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


def diebold_mariano(
    e1: pl.Expr | str,
    e2: pl.Expr | str,
    loss: Literal["squared", "absolute"] = "squared",
    horizon: int = 1,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    varestimator: Literal["acf", "bartlett"] = "acf",
) -> pl.Expr:
    """Diebold-Mariano test for comparing forecast accuracy.

    Tests the null hypothesis that two forecasts have equal predictive accuracy.

    Parameters
    ----------
    e1 : pl.Expr
        Forecast errors from model 1.
    e2 : pl.Expr
        Forecast errors from model 2.
    loss : {"squared", "absolute"}, default "squared"
        Loss function to use.
    horizon : int, default 1
        Forecast horizon (for variance adjustment).
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative hypothesis direction.
    varestimator : {"acf", "bartlett"}, default "acf"
        Variance estimator to use.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' and 'p_value'.

    References
    ----------
    Diebold, F.X. and Mariano, R.S. (1995) "Comparing Predictive Accuracy"
    """
    e1_clean = _to_expr(e1).cast(pl.Float64)
    e2_clean = _to_expr(e2).cast(pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_diebold_mariano",
        args=[
            e1_clean,
            e2_clean,
            pl.lit(loss, dtype=pl.String),
            pl.lit(horizon, dtype=pl.UInt32),
            pl.lit(alternative, dtype=pl.String),
            pl.lit(varestimator, dtype=pl.String),
        ],
        returns_scalar=True,
    )


def permutation_t_test(
    x: pl.Expr | str,
    y: pl.Expr | str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr:
    """Permutation t-test for comparing two samples.

    Non-parametric alternative to the t-test that makes no distributional assumptions.

    Parameters
    ----------
    x : pl.Expr
        First sample.
    y : pl.Expr
        Second sample.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative hypothesis.
    n_permutations : int, default 999
        Number of permutations.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic' and 'p_value'.
    """
    x_clean = _to_expr(x).cast(pl.Float64)
    y_clean = _to_expr(y).cast(pl.Float64)

    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_permutation_t_test",
        args=[
            x_clean,
            y_clean,
            pl.lit(alternative, dtype=pl.String),
            pl.lit(n_permutations, dtype=pl.UInt32),
            seed_expr,
        ],
        returns_scalar=True,
    )


def clark_west(
    e1: pl.Expr | str,
    e2: pl.Expr | str,
    horizon: int = 1,
) -> pl.Expr:
    """Clark-West test for nested model comparison.

    Tests whether a larger (unrestricted) model provides significantly
    better forecasts than a smaller (restricted) nested model.

    Parameters
    ----------
    e1 : pl.Expr
        Forecast errors from the restricted (smaller) model.
    e2 : pl.Expr
        Forecast errors from the unrestricted (larger) model.
    horizon : int, default 1
        Forecast horizon (for HAC variance adjustment).

    Returns
    -------
    pl.Expr
        Struct with fields ``statistic`` (Float64, the Clark-West MSPE-adjusted
        t-ratio with a HAC variance for ``horizon``), ``p_value`` (Float64,
        one-sided upper-tail normal p-value ``P(Z > statistic)``; small values
        favour the unrestricted model) and ``p_value_two_sided`` (Float64,
        ``2 * P(Z > |statistic|)``). Invalid input (fewer than 3 observations,
        unequal lengths, non-finite errors) gives NaN in every field.
        ``p_value_two_sided`` was added in 0.11.0.

    References
    ----------
    Clark, T.E. and West, K.D. (2007) "Approximately Normal Tests for Equal
    Predictive Accuracy in Nested Models"
    """
    e1_clean = _to_expr(e1).cast(pl.Float64)
    e2_clean = _to_expr(e2).cast(pl.Float64)

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_clark_west",
        args=[
            e1_clean,
            e2_clean,
            pl.lit(horizon, dtype=pl.UInt32),
        ],
        returns_scalar=True,
    )


def spa_test(
    benchmark: pl.Expr | str,
    *models: pl.Expr | str,
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr:
    """Superior Predictive Ability (SPA) test.

    Tests whether any alternative model significantly outperforms a benchmark.

    Parameters
    ----------
    benchmark : pl.Expr
        Losses from the benchmark model.
    *models : pl.Expr
        Losses from alternative models (one or more).
    n_bootstrap : int, default 999
        Number of bootstrap replications.
    block_length : float, default 5.0
        Average block length for stationary bootstrap.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic', 'p_value_consistent', 'p_value_upper',
        'best_model_idx', 'p_value_lower'.
        ``statistic`` is Hansen's (2005) studentized statistic
        ``max(sqrt(n) * mean(d_k) / omega_k, 0)``; ``p_value_lower``,
        ``p_value_consistent`` and ``p_value_upper`` are Hansen's SPA_l, SPA_c
        and SPA_u p-values
        (``p_value_lower <= p_value_consistent <= p_value_upper``). Inputs the
        test cannot handle (``n_bootstrap == 0``, fewer than 2 observations,
        non-positive ``block_length``) give NaN.

        .. versionchanged:: 0.10.0
           Follows anofox-statistics 0.8: the statistic is studentized
           (previously about ``sqrt(n)`` times larger) and the consistent /
           upper p-values are no longer swapped. The liberal ``p_value_lower``
           is appended as the last struct field.

    References
    ----------
    Hansen, P.R. (2005) "A Test for Superior Predictive Ability"
    """
    benchmark_clean = _to_expr(benchmark).cast(pl.Float64)
    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    model_args = [_to_expr(m).cast(pl.Float64) for m in models]

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_spa_test",
        args=[
            benchmark_clean,
            pl.lit(n_bootstrap, dtype=pl.UInt32),
            pl.lit(block_length, dtype=pl.Float64),
            seed_expr,
            *model_args,
        ],
        returns_scalar=True,
    )


def model_confidence_set(
    *models: pl.Expr | str,
    alpha: float = 0.1,
    statistic: Literal["range", "max"] = "range",
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
    bootstrap_method: Literal["stationary", "moving_block", "circular", "iid"] = "stationary",
) -> pl.Expr:
    """Model Confidence Set (MCS) procedure.

    Identifies a set of models that contains the best model(s) with
    a given confidence level.

    Parameters
    ----------
    *models : pl.Expr
        Losses from each candidate model (two or more).
    alpha : float, default 0.1
        Significance level (1-alpha confidence).
    statistic : {"range", "max"}, default "range"
        Test statistic type: ``"range"`` is R's ``T_R``, ``"max"`` R's ``T_max``.
    n_bootstrap : int, default 999
        Number of bootstrap replications.
    block_length : float, default 5.0
        Block length of the bootstrap: the expected block length for
        ``"stationary"`` (values below 1 are treated as 1), the fixed block
        length (a positive integer) for ``"moving_block"`` and ``"circular"``;
        ignored for ``"iid"``.
    seed : int, optional
        Random seed for reproducibility.
    bootstrap_method : {"stationary", "moving_block", "circular", "iid"}, default "stationary"
        Resampling scheme of the shared bootstrap indices. ``"moving_block"``
        with ``block_length=k`` is R's ``MCS::MCSprocedure(k = k)``
        (``k = 1`` is the IID bootstrap). The default reproduces earlier
        releases exactly.

        .. versionadded:: 0.10.0

    Returns
    -------
    pl.Expr
        Struct with fields ``included_models`` (List[UInt32], ascending model
        indices in the MCS), ``mcs_p_value`` (Float64, the MCS p-value at which
        elimination stopped), ``mcs_p_values`` (List[Float64], the MCS p-value
        of every model indexed by model position; R's ``MCS p-Value`` column, the
        best model has 1) and ``elimination_order`` (List[UInt32], worst model
        first, best last; R's ``elimination.order``), then (added in 0.11.0)
        ``eliminated_models`` (List[UInt32], the indices of the models removed
        from the MCS, in elimination order; equal to the first
        ``len(eliminated_models)`` entries of ``elimination_order``) and
        ``step_p_values`` (List[Float64], the raw p-value of each tested
        elimination step, before the running maximum; entry ``k`` belongs to
        ``elimination_order[k]``). The procedure stops at the first step whose
        MCS p-value is at least ``alpha``, so ``step_p_values`` covers the
        eliminated models plus that last tested step (at most ``m - 1``
        entries for ``m`` models; empty for a single model).
        ``mcs_p_values[elimination_order[k]]`` is the running maximum
        ``max(step_p_values[:k + 1])`` for the steps listed. Model ``i`` is in
        the MCS iff ``mcs_p_values[i] >= alpha``. Invalid inputs give empty
        lists and a NaN ``mcs_p_value``.

        .. versionchanged:: 0.10.0
           Follows anofox-statistics 0.8 (Hansen, Lunde & Nason 2011 as R
           ``MCS::MCSprocedure``): one set of bootstrap indices is shared by
           all elimination steps, MCS p-values are running maxima, and the
           ``(c + 1) / (B + 1)`` correction is dropped, so ``mcs_p_value`` and
           ``included_models`` can differ from earlier releases.
           ``mcs_p_values`` and ``elimination_order`` are appended as the last
           struct fields.

    Raises
    ------
    ValueError
        If ``bootstrap_method`` is unknown, or ``block_length`` is not a
        positive integer for ``"moving_block"`` / ``"circular"``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "m0": [1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.0, 1.2],
    ...     "m1": [1.5, 1.6, 1.4, 1.7, 1.5, 1.6, 1.4, 1.8],
    ...     "m2": [1.1, 1.0, 1.2, 1.0, 1.1, 0.9, 1.2, 1.0],
    ... })
    >>> df.select(
    ...     ps.model_confidence_set(
    ...         "m0", "m1", "m2", bootstrap_method="moving_block", block_length=1, seed=1
    ...     ).alias("mcs")
    ... ).unnest("mcs")

    References
    ----------
    Hansen, Lunde, and Nason (2011) "The Model Confidence Set"
    """
    if bootstrap_method not in ("stationary", "moving_block", "circular", "iid"):
        raise ValueError(
            "bootstrap_method must be 'stationary', 'moving_block', 'circular' or 'iid', "
            f"got {bootstrap_method!r}"
        )
    if bootstrap_method in ("moving_block", "circular") and not (
        float(block_length).is_integer() and block_length >= 1
    ):
        raise ValueError(
            f"block_length must be a positive integer for bootstrap_method="
            f"{bootstrap_method!r}, got {block_length!r}"
        )
    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)
    model_args = [_to_expr(m).cast(pl.Float64) for m in models]

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_model_confidence_set_with_method",
        args=[
            pl.lit(alpha, dtype=pl.Float64),
            pl.lit(statistic, dtype=pl.String),
            pl.lit(n_bootstrap, dtype=pl.UInt32),
            pl.lit(block_length, dtype=pl.Float64),
            seed_expr,
            pl.lit(bootstrap_method, dtype=pl.String),
            *model_args,
        ],
        returns_scalar=True,
    )


def mspe_adjusted(
    benchmark: pl.Expr | str,
    *models: pl.Expr | str,
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr:
    """MSPE-Adjusted SPA test for nested models.

    A variant of the SPA test that adjusts for the MSPE bias when comparing
    nested models.

    Parameters
    ----------
    benchmark : pl.Expr
        Errors from the benchmark model.
    *models : pl.Expr
        Errors from alternative nested models.
    n_bootstrap : int, default 999
        Number of bootstrap replications.
    block_length : float, default 5.0
        Average block length for stationary bootstrap.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pl.Expr
        Struct containing 'statistic', 'p_value_consistent', 'p_value_upper',
        'best_model_idx', 'p_value_lower'.
        ``statistic`` is Hansen's (2005) studentized statistic
        ``max(sqrt(n) * mean(d_k) / omega_k, 0)``; ``p_value_lower``,
        ``p_value_consistent`` and ``p_value_upper`` are Hansen's SPA_l, SPA_c
        and SPA_u p-values
        (``p_value_lower <= p_value_consistent <= p_value_upper``). Inputs the
        test cannot handle (``n_bootstrap == 0``, fewer than 2 observations,
        non-positive ``block_length``) give NaN.

        .. versionchanged:: 0.10.0
           Follows anofox-statistics 0.8: the statistic is studentized
           (previously about ``sqrt(n)`` times larger) and the consistent /
           upper p-values are no longer swapped. The liberal ``p_value_lower``
           is appended as the last struct field.
    """
    benchmark_clean = _to_expr(benchmark).cast(pl.Float64)
    seed_expr = pl.lit(seed, dtype=pl.UInt64) if seed is not None else pl.lit(None, dtype=pl.UInt64)

    model_args = [_to_expr(m).cast(pl.Float64) for m in models]

    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_mspe_adjusted",
        args=[
            benchmark_clean,
            pl.lit(n_bootstrap, dtype=pl.UInt32),
            pl.lit(block_length, dtype=pl.Float64),
            seed_expr,
            *model_args,
        ],
        returns_scalar=True,
    )
