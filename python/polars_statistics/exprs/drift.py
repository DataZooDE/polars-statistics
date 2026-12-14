"""Univariate data drift between a reference and a current sample.

Wraps the ``drift`` module of anofox-statistics 0.10.1, a port of evidently's
``legacy/calculations/stattests`` validated against R (philentropy, transport,
``prop.test``, ``chisq.test``) and scipy.

* Binned divergences: :func:`psi`, :func:`kl_divergence`, :func:`jensen_shannon`,
  :func:`hellinger`, and the common bins themselves, :func:`binned_proportions`.
* Drift tests on categories: :func:`tvd_test`, :func:`drift_z_test`,
  :func:`chisq_drift`, :func:`g_drift`.
* Decisions: :func:`column_drift` (evidently's 18 per-column tests and its automatic
  test choice), :func:`dataset_drift` (share of drifted columns) and the Python helper
  :func:`drift_report`, which runs ``column_drift`` over the columns of two frames.
* 1-d helpers: :func:`energy_distance_1d`, :func:`empirical_mmd_bandwidth`.

Conventions
-----------
* The reference sample comes first, the current sample second. They can have
  different lengths: pass two columns padded with nulls (nulls are dropped), or one
  long-form value column plus ``is_reference=`` (a boolean mask; rows where it is
  true are the reference, the rest the current sample). The long form is the natural
  layout after an unpivot: ``df.group_by("feature").agg(ps.psi("value",
  is_reference=pl.col("period") == "ref"))``.
* A String column is read as category labels, numeric and boolean columns as
  numbers. For Categorical / Enum columns, or to treat integer codes as labels, pass
  ``categorical=True`` (the column is cast to String). Nulls are dropped, and NaN in
  numeric samples.
* Data that leaves a measure undefined (an empty sample, an infinite value) gives NaN
  rather than an error, so one bad group does not fail a ``group_by``. Every function
  works in ``select``, ``group_by().agg()`` and ``over``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Union

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

Binning = Literal["auto", "sturges", "quantile", "categorical"]
ZeroFill = Union[Literal["evidently"], float]

_BINNINGS = ("auto", "sturges", "quantile", "categorical")

#: evidently's 18 per-column drift tests, by evidently's names.
DRIFT_TESTS = (
    "anderson",
    "chisquare",
    "cramer_von_mises",
    "ed",
    "empirical_mmd",
    "es",
    "fisher_exact",
    "g_test",
    "hellinger",
    "jensenshannon",
    "kl_div",
    "ks",
    "mannw",
    "psi",
    "t_test",
    "TVD",
    "wasserstein",
    "z",
)


def _col(x: pl.Expr | str) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def _plugin(name: str, args: list[pl.Expr]) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=args,
        returns_scalar=True,
    )


def _samples(
    reference: pl.Expr | str,
    current: pl.Expr | str | None,
    is_reference: pl.Expr | str | None,
    categorical: bool | None,
) -> list[pl.Expr]:
    """The reference and current sample expressions (wide or long form)."""
    value = _col(reference)
    if is_reference is not None:
        if current is not None:
            raise ValueError("pass either current or is_reference, not both")
        mask = _col(is_reference).cast(pl.Boolean)
        ref, cur = value.filter(mask), value.filter(~mask)
    elif current is None:
        raise ValueError("current is required unless is_reference is given")
    else:
        ref, cur = value, _col(current)
    if categorical:
        ref, cur = ref.cast(pl.String), cur.cast(pl.String)
    return [ref, cur]


def _bool_lit(v: bool | None) -> pl.Expr:
    return pl.lit(v, dtype=pl.Boolean)


def _check_binning(binning: str, n_bins: int) -> None:
    if binning not in _BINNINGS:
        raise ValueError(f"binning must be one of {_BINNINGS}, got {binning!r}")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")


def _zero_fill_lit(zero_fill: ZeroFill) -> pl.Expr:
    if isinstance(zero_fill, str):
        if zero_fill != "evidently":
            raise ValueError(f"zero_fill must be 'evidently' or a positive number, got {zero_fill!r}")
        return pl.lit(None, dtype=pl.Float64)
    if isinstance(zero_fill, bool) or not (math.isfinite(zero_fill) and zero_fill > 0):
        raise ValueError(f"zero_fill must be 'evidently' or a positive number, got {zero_fill!r}")
    return pl.lit(float(zero_fill), dtype=pl.Float64)


def _base_lit(base: float | None) -> pl.Expr:
    if base is None:
        return pl.lit(None, dtype=pl.Float64)
    if isinstance(base, bool) or not (math.isfinite(base) and base > 0 and base != 1):
        raise ValueError(f"base must be a finite positive number other than 1, got {base!r}")
    return pl.lit(float(base), dtype=pl.Float64)


def _seed_lit(seed: int | None) -> pl.Expr:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return pl.lit(seed, dtype=pl.UInt64)


def _n_perm_lit(n_permutations: int) -> pl.Expr:
    if (
        isinstance(n_permutations, bool)
        or not isinstance(n_permutations, int)
        or n_permutations < 1
    ):
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}")
    return pl.lit(n_permutations, dtype=pl.UInt32)


def _divergence(
    name: str,
    reference: pl.Expr | str,
    current: pl.Expr | str | None,
    is_reference: pl.Expr | str | None,
    binning: Binning,
    n_bins: int,
    zero_fill: ZeroFill,
    base: float | None,
    categorical: bool | None,
    proportions: bool,
) -> pl.Expr:
    _check_binning(binning, n_bins)
    if proportions:
        if is_reference is not None or current is None:
            raise ValueError("proportions=True needs two proportion columns (no is_reference)")
        samples = [_col(reference), _col(current)]
    else:
        samples = _samples(reference, current, is_reference, categorical)
    return _plugin(
        name,
        [
            *samples,
            pl.lit(binning, dtype=pl.String),
            pl.lit(n_bins, dtype=pl.UInt32),
            _zero_fill_lit(zero_fill),
            _base_lit(base),
            _bool_lit(categorical),
            _bool_lit(proportions),
        ],
    )


def psi(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    zero_fill: ZeroFill = "evidently",
    categorical: bool | None = None,
    proportions: bool = False,
) -> pl.Expr:
    """
    Population stability index (PSI) of a current against a reference sample.

    ``PSI = sum((p_i - q_i) * ln(p_i / q_i))`` over common bins, with ``p`` the
    reference and ``q`` the current proportions after replacing zero proportions
    (``zero_fill``). Common rules of thumb: below 0.1 no shift, 0.1-0.25 a moderate
    shift, above 0.25 a large shift. evidently's ``"psi"`` drift test flags drift at
    ``PSI >= 0.1``.

    Parameters
    ----------
    reference : pl.Expr or str
        Reference sample, or the long-form value column when ``is_reference`` is
        given. Numeric samples are binned, labels counted per category.
    current : pl.Expr or str, optional
        Current sample. Omit it when ``is_reference`` is given.
    is_reference : pl.Expr or str, optional
        Boolean mask over ``reference``: true rows are the reference sample, the
        others the current sample.
    binning : {"auto", "sturges", "quantile", "categorical"}, default "auto"
        How numeric samples are binned. ``"auto"`` is evidently's rule:
        equal-width Sturges bins over the pooled sample when the reference has more
        than 20 distinct values, one bin per distinct value otherwise.
        ``"quantile"``: ``n_bins`` bins at the reference quantiles with open outer
        edges (the credit-scoring convention). Ignored for label samples.
    n_bins : int, default 10
        Number of quantile bins (``binning="quantile"`` only).
    zero_fill : "evidently" or float, default "evidently"
        Replacement for zero proportions: evidently's rule (``1e-4``, or
        ``min_nonzero / 1e6`` when the smallest non-zero proportion is below
        ``1e-4``), or a positive constant.
    categorical : bool, optional
        ``True`` reads both samples as labels (cast to String). Categorical / Enum
        columns need it; without it the plugin call fails. ``False`` reads numbers.
        By default String columns are labels, the others numbers.
    proportions : bool, default False
        ``reference`` and ``current`` are already binned proportions of equal length
        (one row per bin).

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, divergence: f64, n_bins: u32, n_reference: u32,
        n_current: u32}. ``divergence`` is the Jensen-Shannon divergence for
        :func:`jensen_shannon` and NaN for the other measures; the sample sizes are
        null with ``proportions=True``. Invalid data gives a NaN statistic.

    Raises
    ------
    ValueError
        For an unknown ``binning``, ``n_bins < 1``, a non-positive ``zero_fill``, or
        both / neither of ``current`` and ``is_reference``.

    See Also
    --------
    kl_divergence, jensen_shannon, hellinger, binned_proportions, column_drift

    Notes
    -----
    Validated against philentropy on evidently's bins (``drift_reference.csv``).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> ref = pl.DataFrame({"x": [float(i % 10) for i in range(100)]})
    >>> cur = pl.DataFrame({"x": [float(i % 10) + (i % 3 == 0) for i in range(80)]})
    >>> df = pl.concat([ref.with_columns(ref=True), cur.with_columns(ref=False)])
    >>> df.select(ps.psi("x", is_reference="ref").alias("psi")).unnest("psi")
    """
    return _divergence(
        "pl_psi",
        reference,
        current,
        is_reference,
        binning,
        n_bins,
        zero_fill,
        None,
        categorical,
        proportions,
    )


def kl_divergence(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    zero_fill: ZeroFill = "evidently",
    base: float | None = None,
    categorical: bool | None = None,
    proportions: bool = False,
) -> pl.Expr:
    """
    Kullback-Leibler divergence ``KL(reference || current)`` on common bins.

    ``KL = sum(p_i * log(p_i / q_i))`` after the zero fill and renormalising both
    proportion vectors to sum to 1 (evidently's ``kl_div`` test, drift at
    ``KL >= 0.1``). Not symmetric; see :func:`jensen_shannon` for a symmetric
    alternative.

    Parameters
    ----------
    reference, current, is_reference, binning, n_bins, zero_fill, categorical, proportions
        As in :func:`psi`.
    base : float, optional
        Logarithm base; natural log by default (``2`` gives bits).

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, divergence: f64, n_bins: u32, n_reference: u32,
        n_current: u32}. ``divergence`` is the Jensen-Shannon divergence for
        :func:`jensen_shannon` and NaN for the other measures; the sample sizes are
        null with ``proportions=True``. Invalid data gives a NaN statistic.

    Raises
    ------
    ValueError
        As :func:`psi`, and for a ``base`` that is not finite, positive and not 1.

    See Also
    --------
    psi, jensen_shannon

    Notes
    -----
    Validated against ``philentropy::KL`` on evidently's bins.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", "c"], "cur": ["a", "b", "b", "b"]})
    >>> df.select(ps.kl_divergence("ref", "cur", base=2).alias("kl")).unnest("kl")
    """
    return _divergence(
        "pl_kl_divergence",
        reference,
        current,
        is_reference,
        binning,
        n_bins,
        zero_fill,
        base,
        categorical,
        proportions,
    )


def jensen_shannon(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    base: float | None = None,
    categorical: bool | None = None,
    proportions: bool = False,
) -> pl.Expr:
    """
    Jensen-Shannon distance between a reference and a current sample.

    The square root of the Jensen-Shannon divergence
    ``JSD = (KL(p || m) + KL(q || m)) / 2`` with ``m = (p + q) / 2`` (scipy
    ``jensenshannon``). Symmetric and bounded: at most ``sqrt(ln 2)``, or 1 with
    ``base=2``. evidently's ``jensenshannon`` test flags drift at ``>= 0.1``. No zero
    fill is needed.

    Parameters
    ----------
    reference, current, is_reference, binning, n_bins, categorical, proportions
        As in :func:`psi`.
    base : float, optional
        Logarithm base; natural log by default.

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, divergence: f64, n_bins: u32, n_reference: u32,
        n_current: u32}. ``divergence`` is the Jensen-Shannon divergence for
        :func:`jensen_shannon` and NaN for the other measures; the sample sizes are
        null with ``proportions=True``. Invalid data gives a NaN statistic.

    Raises
    ------
    ValueError
        As :func:`kl_divergence`.

    See Also
    --------
    kl_divergence, hellinger

    Notes
    -----
    The distance matches scipy; the divergence matches ``philentropy::JSD``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", "c"], "cur": ["a", "b", "b", "b"]})
    >>> df.select(ps.jensen_shannon("ref", "cur").alias("js")).unnest("js")
    """
    return _divergence(
        "pl_jensen_shannon",
        reference,
        current,
        is_reference,
        binning,
        n_bins,
        "evidently",
        base,
        categorical,
        proportions,
    )


def hellinger(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    categorical: bool | None = None,
    proportions: bool = False,
) -> pl.Expr:
    """
    Hellinger distance between a reference and a current sample.

    ``H = sqrt(1 - sum(sqrt(p_i * q_i)))`` on common bins, in ``[0, 1]``
    (evidently's ``hellinger`` test, drift at ``H >= 0.1``).

    Parameters
    ----------
    reference, current, is_reference, binning, n_bins, categorical, proportions
        As in :func:`psi`. With ``binning="auto"`` and more than 20 distinct
        reference values, evidently counts the Sturges bins from the number of
        distinct pooled values rather than the pooled sample size; ``"sturges"``
        uses the sample size, as the other measures do.

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, divergence: f64, n_bins: u32, n_reference: u32,
        n_current: u32}. ``divergence`` is the Jensen-Shannon divergence for
        :func:`jensen_shannon` and NaN for the other measures; the sample sizes are
        null with ``proportions=True``. Invalid data gives a NaN statistic.

    Raises
    ------
    ValueError
        As :func:`psi`.

    See Also
    --------
    jensen_shannon, psi

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": [1, 1, 2, 3], "cur": [1, 2, 2, 2]})
    >>> df.select(ps.hellinger("ref", "cur").alias("h")).unnest("h")
    """
    return _divergence(
        "pl_hellinger",
        reference,
        current,
        is_reference,
        binning,
        n_bins,
        "evidently",
        None,
        categorical,
        proportions,
    )


def binned_proportions(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    categorical: bool | None = None,
) -> pl.Expr:
    """
    Proportions of a reference and a current sample on common bins.

    The bins behind :func:`psi`, :func:`kl_divergence` and :func:`jensen_shannon`,
    without zero fill.

    Parameters
    ----------
    reference, current, is_reference, binning, n_bins, categorical
        As in :func:`psi`.

    Returns
    -------
    pl.Expr
        Struct{labels: list[str], reference: list[f64], current: list[f64]}, parallel
        lists with one entry per bin. ``labels`` holds the sorted categories when the
        bins are categories (label samples, ``binning="categorical"``, or ``"auto"``
        with at most 20 distinct reference values) and is empty for histogram bins.
        Invalid data gives empty lists.

    Raises
    ------
    ValueError
        For an unknown ``binning`` or ``n_bins < 1``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", None], "cur": ["b", "c", "c", "c"]})
    >>> df.select(ps.binned_proportions("ref", "cur").alias("b")).unnest("b").explode(
    ...     "labels", "reference", "current"
    ... )
    """
    _check_binning(binning, n_bins)
    return _plugin(
        "pl_binned_proportions",
        [
            *_samples(reference, current, is_reference, categorical),
            pl.lit(binning, dtype=pl.String),
            pl.lit(n_bins, dtype=pl.UInt32),
            _bool_lit(categorical),
        ],
    )


def tvd_test(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    n_permutations: int = 1000,
    seed: int | None = None,
    categorical: bool | None = None,
) -> pl.Expr:
    """
    Total variation distance between category distributions, with a permutation test.

    ``TVD = 0.5 * sum|p_i - q_i|`` over the categories of both samples, and the
    p-value ``(1 + #{TVD* >= TVD}) / (1 + n_permutations)`` from random relabellings
    of the pooled sample (evidently's ``TVD`` test, drift at ``p < 0.1``).

    Parameters
    ----------
    reference, current, is_reference, categorical
        As in :func:`psi`. Numbers are compared as categories (one per value).
    n_permutations : int, default 1000
        Number of relabellings.
    seed : int, optional
        Random seed; the p-value is Monte-Carlo and depends on it.

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, p_value: f64, n_categories: u32, n_permutations: u32,
        n_reference: u32, n_current: u32}. Invalid data gives NaN.

    Raises
    ------
    ValueError
        For ``n_permutations < 1`` or a negative ``seed``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", "c"], "cur": ["a", "b", "b", "b"]})
    >>> df.select(ps.tvd_test("ref", "cur", seed=1).alias("t")).unnest("t")
    """
    return _plugin(
        "pl_tvd_test",
        [
            *_samples(reference, current, is_reference, categorical),
            _n_perm_lit(n_permutations),
            _seed_lit(seed),
            _bool_lit(categorical),
        ],
    )


def drift_z_test(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    categorical: bool | None = None,
) -> pl.Expr:
    """
    Two-proportion z test for drift in a binary (or categorical) column.

    Compares the share of values other than the smallest category (for a 0/1 column,
    the share of ones) between the samples: R ``prop.test(c(x1, x2), c(n1, n2),
    correct = FALSE)``, evidently's ``z`` test (drift at ``p < 0.05``). The two-sided
    p-value is that of ``X^2 = z^2`` on one degree of freedom. With one category in
    both samples ``z = 0`` and ``p = 1``.

    Parameters
    ----------
    reference, current, is_reference, categorical
        As in :func:`psi`. Numbers are compared as categories.
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        Alternative for ``estimate_reference - estimate_current``.

    Returns
    -------
    pl.Expr
        Struct{statistic: f64 (z), p_value: f64, estimate_reference: f64,
        estimate_current: f64, n_categories: u32, n_reference: u32, n_current: u32}.
        Invalid data gives NaN.

    Raises
    ------
    ValueError
        For an unknown ``alternative``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": [0, 0, 1, 0, 1, 0], "cur": [1, 1, 0, 1, 1, 1]})
    >>> df.select(ps.drift_z_test("ref", "cur").alias("z")).unnest("z")
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(
            f"alternative must be 'two-sided', 'less' or 'greater', got {alternative!r}"
        )
    return _plugin(
        "pl_drift_z_test",
        [
            *_samples(reference, current, is_reference, categorical),
            pl.lit(alternative, dtype=pl.String),
            _bool_lit(categorical),
        ],
    )


def _gof(
    name: str,
    reference: pl.Expr | str,
    current: pl.Expr | str | None,
    is_reference: pl.Expr | str | None,
    categorical: bool | None,
) -> pl.Expr:
    return _plugin(
        name,
        [*_samples(reference, current, is_reference, categorical), _bool_lit(categorical)],
    )


def chisq_drift(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    categorical: bool | None = None,
) -> pl.Expr:
    """
    Chi-squared goodness-of-fit test of the current categories against the reference.

    The current category counts are tested against the reference proportions:
    ``expected = reference counts * n_current / n_reference`` (scipy
    ``chisquare(f_obs, f_exp)``, evidently's ``chisquare`` test, drift at
    ``p < 0.05``). A category absent from the reference gives an infinite statistic
    and ``p = 0``.

    Parameters
    ----------
    reference, current, is_reference, categorical
        As in :func:`psi`. Numbers are compared as categories.

    Returns
    -------
    pl.Expr
        Struct{statistic: f64, df: f64, p_value: f64, categories: list[str],
        expected: list[f64], residuals: list[f64]}; the lists are parallel, one entry
        per category (sorted; numerically for numbers), ``residuals`` the Pearson
        residuals ``(O - E) / sqrt(E)``. Invalid data gives NaN and empty lists.

    See Also
    --------
    g_drift : The likelihood-ratio form.
    chisq_test : The test of independence of a contingency table.

    Notes
    -----
    Validated against R ``chisq.test(x, p = reference proportions)``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", "b"], "cur": ["a", "b", "b", "b"]})
    >>> df.select(ps.chisq_drift("ref", "cur").alias("c")).unnest("c")
    """
    return _gof("pl_chisq_drift", reference, current, is_reference, categorical)


def g_drift(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    categorical: bool | None = None,
) -> pl.Expr:
    """
    G (log-likelihood ratio) goodness-of-fit test of the current categories.

    As :func:`chisq_drift` with ``G = 2 * sum(O * ln(O / E))`` (scipy
    ``power_divergence(lambda_="log-likelihood")``, evidently's ``g_test``, drift at
    ``p < 0.1``).

    Parameters
    ----------
    reference, current, is_reference, categorical
        As in :func:`psi`.

    Returns
    -------
    pl.Expr
        Struct as :func:`chisq_drift`.

    See Also
    --------
    chisq_drift

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"ref": ["a", "a", "b", "b"], "cur": ["a", "b", "b", "b"]})
    >>> df.select(ps.g_drift("ref", "cur").alias("g")).unnest("g")
    """
    return _gof("pl_g_drift", reference, current, is_reference, categorical)


def _check_test(test: str | None) -> str | None:
    if test is None:
        return None
    if test.lower() == "tvd":
        return "TVD"
    if test not in DRIFT_TESTS:
        raise ValueError(f"test must be None or one of {DRIFT_TESTS}, got {test!r}")
    return test


def column_drift(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    test: str | None = None,
    threshold: float | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    zero_fill: ZeroFill = "evidently",
    n_permutations: int = 1000,
    seed: int | None = None,
    categorical: bool | None = None,
) -> pl.Expr:
    """
    Drift decision for one column, with evidently's tests and defaults.

    Runs one of evidently's 18 drift tests and compares its score with a threshold.
    p-value tests flag drift when ``score < threshold`` (``ks`` and
    ``cramer_von_mises``: ``<=``); distances when ``score >= threshold`` (``ed``:
    ``>``).

    With ``test=None`` the test follows evidently's rule. Numbers, reference of at
    most 1000 rows: ``ks`` with more than 5 distinct pooled values, ``chisquare``
    with 3-5, ``z`` with at most 2; larger reference: ``wasserstein`` with more than
    5 distinct values, ``jensenshannon`` otherwise. Labels: ``chisquare`` (more than
    2 categories) or ``z`` for a reference of at most 1000 rows, ``jensenshannon``
    otherwise. The chosen test is returned.

    Parameters
    ----------
    reference, current, is_reference, categorical
        As in :func:`psi`.
    test : str, optional
        One of ``"anderson"``, ``"chisquare"``, ``"cramer_von_mises"``, ``"ed"``
        (energy distance), ``"empirical_mmd"``, ``"es"`` (Epps-Singleton),
        ``"fisher_exact"`` (binary columns), ``"g_test"``, ``"hellinger"``,
        ``"jensenshannon"``, ``"kl_div"``, ``"ks"``, ``"mannw"``, ``"psi"``,
        ``"t_test"``, ``"TVD"``, ``"wasserstein"`` (normed by the reference SD) or
        ``"z"``. Label samples accept only the category tests (``psi``, ``kl_div``,
        ``jensenshannon``, ``hellinger``, ``chisquare``, ``g_test``, ``z``,
        ``fisher_exact``, ``TVD``).
    threshold : float, optional
        Drift threshold; by default 0.05 for ``ks``, ``es``, ``mannw``, ``t_test``,
        ``chisquare`` and ``z``, and 0.1 for the others.
    binning, n_bins, zero_fill
        Binning of the divergence tests, as in :func:`psi`.
    n_permutations : int, default 1000
        Permutations of the ``empirical_mmd`` and ``TVD`` tests.
    seed : int, optional
        Random seed of the permutation tests.

    Returns
    -------
    pl.Expr
        Struct{test: str, score: f64, threshold: f64, drifted: bool}. Invalid data
        gives a NaN score and a null ``drifted``.

    Raises
    ------
    ValueError
        For an unknown ``test`` or ``binning``, a non-finite ``threshold`` and the
        other invalid arguments of :func:`psi` and :func:`tvd_test`.
    polars.exceptions.ComputeError
        At evaluation, for a numeric-only test on a label column.

    See Also
    --------
    dataset_drift, drift_report

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame(
    ...     {
    ...         "feature": ["a"] * 8 + ["b"] * 8,
    ...         "value": [1.0, 2, 3, 4, 2, 3, 4, 5] + [1.0, 1, 2, 2, 1, 2, 1, 2],
    ...         "ref": [True, True, True, True, False, False, False, False] * 2,
    ...     }
    ... )
    >>> df.group_by("feature").agg(
    ...     ps.column_drift("value", is_reference="ref").alias("d")
    ... ).unnest("d")
    """
    test = _check_test(test)
    if threshold is not None and (isinstance(threshold, bool) or not math.isfinite(threshold)):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    _check_binning(binning, n_bins)
    return _plugin(
        "pl_column_drift",
        [
            *_samples(reference, current, is_reference, categorical),
            pl.lit(test, dtype=pl.String),
            pl.lit(None if threshold is None else float(threshold), dtype=pl.Float64),
            pl.lit(binning, dtype=pl.String),
            pl.lit(n_bins, dtype=pl.UInt32),
            _zero_fill_lit(zero_fill),
            _n_perm_lit(n_permutations),
            _seed_lit(seed),
            _bool_lit(categorical),
        ],
    )


def dataset_drift(drifted: pl.Expr | str, drift_share: float = 0.5) -> pl.Expr:
    """
    Dataset-level drift from per-column drift decisions.

    The dataset drifts when the share of drifted columns is at least ``drift_share``
    (evidently's ``DatasetDriftMetric``).

    Parameters
    ----------
    drifted : pl.Expr or str
        Boolean drift decision per column, e.g. the ``drifted`` field of
        :func:`column_drift`. Nulls are dropped.
    drift_share : float, default 0.5
        Share of drifted columns at which the dataset drifts, in ``[0, 1]``.

    Returns
    -------
    pl.Expr
        Struct{n_columns: u32, n_drifted: u32, share_drifted: f64,
        dataset_drift: bool}. No decisions give a NaN share and a null decision.

    Raises
    ------
    ValueError
        If ``drift_share`` is not in ``[0, 1]``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"drifted": [True, False, True]})
    >>> df.select(ps.dataset_drift("drifted").alias("d")).unnest("d")
    """
    if isinstance(drift_share, bool) or not (0.0 <= drift_share <= 1.0):
        raise ValueError(f"drift_share must be in [0, 1], got {drift_share!r}")
    return _plugin(
        "pl_dataset_drift",
        [_col(drifted).cast(pl.Boolean), pl.lit(float(drift_share), dtype=pl.Float64)],
    )


def energy_distance_1d(
    reference: pl.Expr | str,
    current: pl.Expr | str | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Energy distance between two numeric samples (scipy's definition).

    ``sqrt(2 E|X - Y| - E|X - X'| - E|Y - Y'|)``, scipy ``energy_distance`` and
    evidently's ``ed`` drift score. :func:`energy_distance` is the permutation test
    on the unsquared V-statistic.

    Parameters
    ----------
    reference, current, is_reference
        As in :func:`psi` (numeric samples).

    Returns
    -------
    pl.Expr
        Struct{distance: f64}. Invalid data gives NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"x": [0.0, 1.0, 3.0], "y": [5.0, 6.0, 8.0]})
    >>> df.select(ps.energy_distance_1d("x", "y").alias("e")).unnest("e")
    """
    samples = _samples(reference, current, is_reference, None)
    return _plugin("pl_energy_distance_1d", [s.cast(pl.Float64) for s in samples])


def empirical_mmd_bandwidth(reference: pl.Expr | str) -> pl.Expr:
    """
    Gaussian-kernel bandwidth of evidently's ``empirical_mmd`` drift test.

    ``sqrt(median(d^2) / 2)`` over all pairwise squared differences of the reference
    sample, including the zero diagonal (``sqrt(1/2)`` when that median is 0).

    Parameters
    ----------
    reference : pl.Expr or str
        Numeric reference sample. Nulls and NaN are dropped.

    Returns
    -------
    pl.Expr
        Struct{bandwidth: f64}. Invalid data gives NaN.

    See Also
    --------
    mmd_test : MMD permutation test with a chosen kernel.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame({"x": [0.0, 1.0, 3.0, 4.0]})
    >>> df.select(ps.empirical_mmd_bandwidth("x").alias("b")).unnest("b")
    """
    return _plugin("pl_empirical_mmd_bandwidth", [_col(reference).cast(pl.Float64)])


def _is_label_dtype(dtype: pl.DataType) -> bool:
    return dtype == pl.String or dtype == pl.Categorical or dtype == pl.Enum


def drift_report(
    reference: pl.DataFrame | pl.LazyFrame,
    current: pl.DataFrame | pl.LazyFrame,
    columns: Sequence[str] | None = None,
    *,
    test: str | None = None,
    threshold: float | None = None,
    binning: Binning = "auto",
    n_bins: int = 10,
    zero_fill: ZeroFill = "evidently",
    n_permutations: int = 1000,
    seed: int | None = None,
) -> pl.DataFrame:
    """
    Per-column drift between a reference and a current frame.

    Runs :func:`column_drift` on every column (String, Categorical and Enum columns as
    labels, the others as numbers) and returns one row per column. Pass the
    ``drifted`` column to :func:`dataset_drift` for the dataset decision.

    Parameters
    ----------
    reference : pl.DataFrame or pl.LazyFrame
        Reference data.
    current : pl.DataFrame or pl.LazyFrame
        Current data.
    columns : sequence of str, optional
        Columns to compare; by default the columns present in both frames, in the
        order of ``reference``.
    test, threshold, binning, n_bins, zero_fill, n_permutations, seed
        As in :func:`column_drift`; ``test=None`` picks each column's test by
        evidently's rule.

    Returns
    -------
    pl.DataFrame
        Columns ``column`` (str), ``test`` (str), ``score``, ``threshold`` (f64) and
        ``drifted`` (bool).

    Raises
    ------
    ValueError
        For a column missing from either frame, or invalid test arguments.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> ref = pl.DataFrame({"x": [1.0, 2, 3, 4, 5, 6], "g": ["a", "b", "a", "b", "a", "b"]})
    >>> cur = pl.DataFrame({"x": [4.0, 5, 6, 7, 8], "g": ["a", "a", "a", "a", "b"]})
    >>> report = ps.drift_report(ref, cur)
    >>> report.select(ps.dataset_drift("drifted").alias("d")).unnest("d")
    """
    ref = reference.collect() if isinstance(reference, pl.LazyFrame) else reference
    cur = current.collect() if isinstance(current, pl.LazyFrame) else current
    if columns is None:
        columns = [c for c in ref.columns if c in cur.columns]
    missing = [c for c in columns if c not in ref.columns or c not in cur.columns]
    if missing:
        raise ValueError(f"columns missing from reference or current: {missing}")
    flag = "__is_reference__"
    rows = []
    for name in columns:
        label = _is_label_dtype(ref.schema[name]) or _is_label_dtype(cur.schema[name])
        dtype = pl.String if label else pl.Float64
        both = pl.concat(
            [
                ref.select(pl.col(name).cast(dtype), pl.lit(True).alias(flag)),
                cur.select(pl.col(name).cast(dtype), pl.lit(False).alias(flag)),
            ]
        )
        res = both.select(
            column_drift(
                name,
                is_reference=flag,
                test=test,
                threshold=threshold,
                binning=binning,
                n_bins=n_bins,
                zero_fill=zero_fill,
                n_permutations=n_permutations,
                seed=seed,
                categorical=label,
            ).alias("d")
        ).unnest("d")
        rows.append(res.select(pl.lit(name).alias("column"), pl.all()))
    if not rows:
        return pl.DataFrame(
            schema={
                "column": pl.String,
                "test": pl.String,
                "score": pl.Float64,
                "threshold": pl.Float64,
                "drifted": pl.Boolean,
            }
        )
    return pl.concat(rows)
