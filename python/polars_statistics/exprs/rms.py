"""rms-style term inference: Wald chunk tests per term (``wald_anova``, as
``rms::anova``) and fast backward step-down (``fastbw``, as ``rms::fastbw``),
backed by ``anofox_regression::inference``.

Both work on terms, not columns: a ``rcs(age, 4)`` term is tested (or deleted)
as one chunk of three columns. The term structure comes from a formula through
:class:`polars_statistics.Terms`. Each has two forms:

- an expression (``wald_anova``, ``fastbw``) that fits an OLS or logistic model
  per group and works inside ``group_by`` / ``over``;
- a function on any fit's coefficients and covariance
  (``wald_anova_from_fit``, ``fastbw_from_fit``), e.g. a robust, cluster or
  bootstrap covariance, or a model polars-statistics does not fit here.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl
from polars.plugins import register_plugin_function

from polars_statistics.formula.model_terms import Terms

LIB = Path(__file__).parent.parent

_MODELS = ("ols", "logistic")


def _as_terms(formula: str | Terms, what: str, *, need_response: bool) -> Terms:
    t = Terms.from_formula(formula) if isinstance(formula, str) else formula
    if not isinstance(t, Terms):
        raise TypeError(f"{what}: expected a formula string or ps.Terms, got {type(formula)!r}")
    if need_response and t.response is None:
        raise ValueError(f"{what}: the formula needs a response, e.g. 'y ~ rcs(x, 4) + z'")
    return t


def _response(t: Terms) -> str:
    assert t.response is not None  # checked by _as_terms(need_response=True)
    return t.response


def _check_model(model: str, what: str) -> str:
    m = str(model).lower()
    if m not in _MODELS:
        raise ValueError(f"{what}: model must be 'ols' or 'logistic', got {model!r}")
    return m


def wald_anova(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    test: Literal["F", "Chisq"] = "F",
) -> pl.Expr:
    """Wald chunk tests per term, as ``rms::anova``.

    Fits ``model`` (with an intercept, on the complete cases) and tests every
    term as one chunk of its columns, the nonlinear part of spline and
    polynomial terms (``Nonlinear``), each interaction, and the totals
    (``TOTAL NONLINEAR``, ``TOTAL INTERACTION``, ``TOTAL NONLINEAR +
    INTERACTION``, ``TOTAL``). A main effect that takes part in an interaction
    is tested together with it (``(Factor+Higher Order Factors)``).

    Parameters
    ----------
    formula : str or Terms
        Model formula with a response, e.g.
        ``"y ~ rcs(age, 4) * sex + rcs(bmi, 3) + cat(site, c('a', 'b', 'c'))"``.
        Interactions must be two-way and their main effects must be in the
        model; ``rcs(x, 4) %ia% rcs(z, 3)`` gives the restricted interaction.
    model : {"ols", "logistic"}, default "ols"
        ``"ols"`` (``rms::ols``) or ``"logistic"`` (``rms::lrm``, 0 / 1
        response).
    test : {"F", "Chisq"}, default "F"
        For OLS: F tests on the residual degrees of freedom (the rms default)
        or χ² tests. Logistic fits always use χ².

    Returns
    -------
    pl.Expr
        Struct with parallel lists ``label`` (rms row label), ``kind``
        (``main_effect``, ``combined_effect``, ``interaction``, ``nonlinear``,
        ``total_nonlinear``, ``total``, ...), ``term`` (the formula term, null
        for totals), ``df``, ``chi_square``, ``f_statistic`` (null for χ²),
        ``p_value`` and ``partial_ss`` (OLS); scalars ``df_residual``,
        ``error_ss``, ``error_ms`` (OLS) and ``n_observations``. A failed fit
        gives empty lists.

    Examples
    --------
    >>> a = df.select(ps.wald_anova("y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4").alias("a"))
    >>> a.explode(pl.col("a").struct.field("label", "df", "f_statistic", "p_value"))
    """
    what = "wald_anova"
    t = _as_terms(formula, what, need_response=True)
    m = _check_model(model, what)
    if test not in ("F", "Chisq"):
        raise ValueError(f"{what}: test must be 'F' or 'Chisq', got {test!r}")
    if m == "logistic" and test == "F":
        test = "Chisq"
    kwargs = {"model": m, "test": test, **t.rms_kwargs()}
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_wald_anova",
        args=[pl.col(_response(t)).cast(pl.Float64), *t.exprs],
        kwargs=kwargs,
        returns_scalar=True,
    )


def _check_fastbw(rule: str, type: str, sls: float, aics: float, k_aic: float, what: str) -> None:
    if rule not in ("aic", "p"):
        raise ValueError(f"{what}: rule must be 'aic' or 'p', got {rule!r}")
    if type not in ("residual", "individual"):
        raise ValueError(f"{what}: type must be 'residual' or 'individual', got {type!r}")
    if not (0.0 < sls <= 1.0):
        raise ValueError(f"{what}: sls must be in (0, 1], got {sls}")
    if not (k_aic > 0.0):
        raise ValueError(f"{what}: k_aic must be positive, got {k_aic}")
    if aics != aics:
        raise ValueError(f"{what}: aics must be a number")


def fastbw(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    rule: Literal["aic", "p"] = "aic",
    type: Literal["residual", "individual"] = "residual",
    sls: float = 0.05,
    aics: float = 0.0,
    k_aic: float = 2.0,
) -> pl.Expr:
    """Fast backward step-down, as ``rms::fastbw``.

    Fits ``model`` and deletes whole terms, one at a time, from the Wald
    statistics of the full fit (no refits; Lawless and Singhal's
    approximation), stopping when the next deletion would break ``rule``.
    The term hierarchy is ignored, as in rms.

    Parameters
    ----------
    formula : str or Terms
        Model formula with a response (see :func:`wald_anova`).
    model : {"ols", "logistic"}, default "ols"
    rule : {"aic", "p"}, default "aic"
        Stop on AIC (delete while ``χ² - k_aic * df < aics``) or on the
        p-value (delete while ``p > sls``).
    type : {"residual", "individual"}, default "residual"
        Test the residual chunk of all deleted terms (rms default) or each
        term alone.
    sls : float, default 0.05
        Significance level to stay, for ``rule="p"``.
    aics : float, default 0.0
        AIC threshold, for ``rule="aic"``.
    k_aic : float, default 2.0
        AIC penalty per degree of freedom (``log(n)`` gives BIC).

    Returns
    -------
    pl.Expr
        Struct with parallel lists over the deleted terms, in deletion order —
        ``deleted``, ``chi_square``, ``df``, ``p_value``,
        ``residual_chi_square``, ``residual_df``, ``residual_p_value``,
        ``aic`` — plus ``kept`` (term names, formula order),
        ``coefficients`` (intercept first, design order, 0 for deleted
        columns) and ``n_observations``.

    Examples
    --------
    >>> f = "y ~ rcs(x1, 4) + x2 + x3 + cat(g, c(1, 2, 3))"
    >>> df.select(ps.fastbw(f, model="logistic").alias("bw"))["bw"][0]["kept"]
    """
    what = "fastbw"
    t = _as_terms(formula, what, need_response=True)
    m = _check_model(model, what)
    _check_fastbw(rule, type, sls, aics, k_aic, what)
    kwargs = {
        "model": m,
        "rule": rule,
        "type": type,
        "sls": float(sls),
        "aics": float(aics),
        "k_aic": float(k_aic),
        **t.rms_kwargs(),
    }
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_fastbw",
        args=[pl.col(_response(t)).cast(pl.Float64), *t.exprs],
        kwargs=kwargs,
        returns_scalar=True,
    )


def _vector(v: Any) -> list[float]:
    return [float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]


def _matrix(v: Any) -> list[list[float]]:
    rows = v.tolist() if hasattr(v, "tolist") else v
    return [[float(x) for x in row] for row in rows]


def _split_intercepts(
    beta: list[float], vcov: list[list[float]], n_intercepts: int, what: str
) -> tuple[list[float], list[list[float]]]:
    if n_intercepts < 0 or n_intercepts > len(beta):
        raise ValueError(f"{what}: n_intercepts must be in [0, len(beta)], got {n_intercepts}")
    k = n_intercepts
    return beta[k:], [row[k:] for row in vcov[k:]]


def wald_anova_from_fit(
    beta: Sequence[float],
    vcov: Sequence[Sequence[float]],
    terms: str | Terms,
    *,
    n_intercepts: int = 1,
    df_residual: float | None = None,
    sigma2: float | None = None,
) -> pl.DataFrame:
    """rms ``anova`` Wald chunk tests from a fit's coefficients and covariance.

    Any estimate qualifies: a model's coefficients with its model, robust,
    cluster-robust or bootstrap covariance, or a fit made elsewhere.

    Parameters
    ----------
    beta : array-like of shape (n_intercepts + p,)
        Coefficients: ``n_intercepts`` intercepts first (ignored), then the
        ``p`` slopes in the design order of ``terms`` (:attr:`Terms.column_names`).
    vcov : array-like of shape (len(beta), len(beta))
        Covariance of ``beta``.
    terms : str or Terms
        The formula (or its :class:`Terms`) the coefficients belong to.
    n_intercepts : int, default 1
        Number of leading intercepts in ``beta`` (0 for slopes only).
    df_residual : float, optional
        Residual degrees of freedom: F tests instead of χ² (as for ``ols``).
    sigma2 : float, optional
        Residual variance: adds ``partial_ss`` and an ``ERROR`` row
        (``anova.rms(ss = TRUE)``).

    Returns
    -------
    pl.DataFrame
        One row per rms anova line: ``label``, ``kind``, ``term``, ``df``,
        ``chi_square``, ``f_statistic``, ``p_value``, ``partial_ss``.

    Examples
    --------
    >>> t = ps.terms("y ~ rcs(age, 4) * sex + chol")
    >>> m = ps.OLS().fit(t.design(df).to_numpy(), df["y"].to_numpy())
    >>> ps.wald_anova_from_fit([m.intercept, *m.coefficients], m.vcov(), t)
    """
    from polars_statistics._polars_statistics import (  # type: ignore[attr-defined]
        _wald_anova,
    )

    what = "wald_anova_from_fit"
    t = _as_terms(terms, what, need_response=False)
    b, v = _split_intercepts(_vector(beta), _matrix(vcov), n_intercepts, what)
    out = _wald_anova(
        b,
        v,
        df_residual=None if df_residual is None else float(df_residual),
        sigma2=None if sigma2 is None else float(sigma2),
        **t.rms_kwargs(),
    )
    error = out.pop("error")
    frame = pl.DataFrame(
        out,
        schema={
            "label": pl.String,
            "kind": pl.String,
            "term": pl.String,
            "df": pl.UInt32,
            "chi_square": pl.Float64,
            "f_statistic": pl.Float64,
            "p_value": pl.Float64,
            "partial_ss": pl.Float64,
        },
    )
    if error is not None:
        dfe, ss, _ms = error
        frame = pl.concat(
            [
                frame,
                pl.DataFrame(
                    {"label": ["ERROR"], "kind": ["error"], "df": [int(dfe)], "partial_ss": [ss]},
                    schema_overrides={"df": pl.UInt32},
                ),
            ],
            how="diagonal",
        )
    return frame


def fastbw_from_fit(
    beta: Sequence[float],
    vcov: Sequence[Sequence[float]],
    terms: str | Terms,
    *,
    n_intercepts: int = 1,
    rule: Literal["aic", "p"] = "aic",
    type: Literal["residual", "individual"] = "residual",
    sls: float = 0.05,
    aics: float = 0.0,
    k_aic: float = 2.0,
) -> dict:
    """rms ``fastbw`` from a fit's coefficients and covariance.

    Parameters
    ----------
    beta : array-like of shape (n_intercepts + p,)
        Coefficients: ``n_intercepts`` intercepts first (never deleted), then
        the slopes in the design order of ``terms``.
    vcov : array-like of shape (len(beta), len(beta))
        Covariance of ``beta``.
    terms : str or Terms
        The formula (or its :class:`Terms`) the coefficients belong to.
    n_intercepts : int, default 1
        Number of leading intercepts (e.g. ``k - 1`` for an ordinal model).
    rule, type, sls, aics, k_aic
        As in :func:`fastbw`.

    Returns
    -------
    dict
        ``deleted`` (pl.DataFrame: ``term``, ``chi_square``, ``df``,
        ``p_value``, ``residual_chi_square``, ``residual_df``,
        ``residual_p_value``, ``aic``, in deletion order), ``kept`` (term
        names), ``coefficients`` and ``vcov`` after deletion (same layout as
        the input; 0 for deleted columns).
    """
    from polars_statistics._polars_statistics import (  # type: ignore[attr-defined]
        _fastbw,
    )

    what = "fastbw_from_fit"
    t = _as_terms(terms, what, need_response=False)
    _check_fastbw(rule, type, sls, aics, k_aic, what)
    out = _fastbw(
        _vector(beta),
        _matrix(vcov),
        int(n_intercepts),
        rule=rule,
        step_type=type,
        sls=float(sls),
        aics=float(aics),
        k_aic=float(k_aic),
        **t.rms_kwargs(),
    )
    deleted = pl.DataFrame(
        {
            "term": out["deleted"],
            "chi_square": out["chi_square"],
            "df": out["df"],
            "p_value": out["p_value"],
            "residual_chi_square": out["residual_chi_square"],
            "residual_df": out["residual_df"],
            "residual_p_value": out["residual_p_value"],
            "aic": out["aic"],
        },
        schema={
            "term": pl.String,
            "chi_square": pl.Float64,
            "df": pl.UInt32,
            "p_value": pl.Float64,
            "residual_chi_square": pl.Float64,
            "residual_df": pl.UInt32,
            "residual_p_value": pl.Float64,
            "aic": pl.Float64,
        },
    )
    return {
        "deleted": deleted,
        "kept": out["kept"],
        "coefficients": out["coefficients"],
        "vcov": out["vcov"],
    }


def _penalty(v: float | None, name: str, what: str) -> float | None:
    if v is None:
        return None
    f = float(v)
    if not (f >= 0.0 and f != float("inf")):
        raise ValueError(f"{what}: {name} must be finite and >= 0, got {v!r}")
    return f


def _penalty_list(v: float | Sequence[float] | None, name: str, what: str) -> list[float]:
    if v is None:
        return []
    values = [v] if isinstance(v, (int, float)) else list(v)
    return [_penalty(x, name, what) for x in values]  # type: ignore[misc]


def _categorical_terms(t: Terms) -> list[int]:
    return [k for k, ti in enumerate(t.terms) if ti.kind == "categorical"]


def rms_penalized(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    simple: float = 0.0,
    nonlinear: float | None = None,
    interaction: float | None = None,
    nonlinear_interaction: float | None = None,
) -> pl.Expr:
    """Penalized (ridge) OLS or logistic model with rms's term-aware penalty,
    as ``ols(penalty =)`` / ``lrm(penalty =)``.

    The penalty is a quadratic form scaled by each column's variance
    (``Penalty.matrix``), with separate multipliers for simple (linear
    main-effect and categorical) columns, nonlinear columns, linear
    interaction columns and nonlinear interaction columns. Categorical terms
    are penalised towards their mean effect, not towards the reference level.
    The intercept is not penalised.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response (see :func:`wald_anova`).
    model : {"ols", "logistic"}, default "ols"
    simple : float, default 0.0
        Penalty of simple columns.
    nonlinear, interaction, nonlinear_interaction : float, optional
        Penalties of the other column types; each defaults to the previous one
        (``nonlinear`` to ``simple``, ``interaction`` to ``nonlinear``,
        ``nonlinear_interaction`` to ``interaction``), as in rms.

    Returns
    -------
    pl.Expr
        Struct: ``coefficients``, ``se`` (from the penalized information) and
        ``se_sandwich`` (rms ``var.penalty = "sandwich"``), intercept first in
        design order; ``term`` and ``effective_df_term`` (effective d.f. per
        term); scalars ``effective_df``, ``lr_chi_square``, ``aic`` (``LR χ² −
        2 · effective df``), ``r_squared`` and ``sigma`` (OLS) and
        ``n_observations``.

    Examples
    --------
    >>> f = "y ~ rcs(age, 4) * sex + cat(site, c('a', 'b', 'c'))"
    >>> df.select(ps.rms_penalized(f, model="logistic", simple=1, nonlinear=4).alias("m"))
    """
    what = "rms_penalized"
    t = _as_terms(formula, what, need_response=True)
    m = _check_model(model, what)
    kwargs = {
        "model": m,
        "simple": _penalty(simple, "simple", what),
        "nonlinear": _penalty(nonlinear, "nonlinear", what),
        "interaction": _penalty(interaction, "interaction", what),
        "nonlinear_interaction": _penalty(nonlinear_interaction, "nonlinear_interaction", what),
        "categorical_terms": _categorical_terms(t),
        **t.rms_kwargs(),
    }
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_rms_penalized",
        args=[pl.col(_response(t)).cast(pl.Float64), *t.exprs],
        kwargs=kwargs,
        returns_scalar=True,
    )


def pentrace(
    formula: str | Terms,
    simple: float | Sequence[float],
    *,
    nonlinear: float | Sequence[float] | None = None,
    interaction: float | Sequence[float] | None = None,
    nonlinear_interaction: float | Sequence[float] | None = None,
    model: Literal["ols", "logistic"] = "ols",
    criterion: Literal["aic_c", "aic", "bic"] = "aic_c",
) -> pl.Expr:
    """Trace of penalized fits over a grid of penalties, as ``rms::pentrace``.

    Fits :func:`rms_penalized` at every combination of the given penalty
    values (``simple`` varying fastest, as R's ``expand.grid``), keeping only
    combinations in which no later component is smaller than an earlier one
    (``complex.more``), and picks the one that maximises ``criterion``.
    Passing only ``simple`` traces one penalty for every column
    (``pentrace(fit, c(0, 0.5, 1, 2))``).

    Parameters
    ----------
    formula : str or Terms
        Formula with a response.
    simple : float or sequence of float
        Values of the simple penalty.
    nonlinear, interaction, nonlinear_interaction : float or sequence, optional
        Values of the other penalties; unset ones fall back as in
        :func:`rms_penalized`.
    model : {"ols", "logistic"}, default "ols"
    criterion : {"aic_c", "aic", "bic"}, default "aic_c"
        ``LR χ² − 2 df (1 + (df + 1)/(n − df − 1))`` (rms default),
        ``LR χ² − 2 df`` or ``LR χ² − df log n``, with the effective d.f.

    Returns
    -------
    pl.Expr
        Struct with parallel lists over the grid — ``simple``, ``nonlinear``,
        ``interaction``, ``nonlinear_interaction`` (after the fallbacks),
        ``df``, ``lr_chi_square``, ``aic``, ``bic``, ``aic_c`` — plus
        ``best`` (0-based row), ``best_coefficients`` (intercept first,
        design order) and ``n_observations``.

    Examples
    --------
    >>> f = "y ~ rcs(x1, 4) * x2 + cat(g, c('a', 'b', 'c'))"
    >>> df.select(ps.pentrace(f, [0, 2], nonlinear=[0, 4, 16], model="logistic").alias("t"))
    """
    what = "pentrace"
    t = _as_terms(formula, what, need_response=True)
    m = _check_model(model, what)
    if criterion not in ("aic_c", "aic", "bic"):
        raise ValueError(f"{what}: criterion must be 'aic_c', 'aic' or 'bic', got {criterion!r}")
    simple_values = _penalty_list(simple, "simple", what)
    if not simple_values:
        raise ValueError(f"{what}: give at least one simple penalty")
    kwargs = {
        "model": m,
        "simple": simple_values,
        "nonlinear": _penalty_list(nonlinear, "nonlinear", what),
        "interaction": _penalty_list(interaction, "interaction", what),
        "nonlinear_interaction": _penalty_list(
            nonlinear_interaction, "nonlinear_interaction", what
        ),
        "criterion": criterion,
        "categorical_terms": _categorical_terms(t),
        **t.rms_kwargs(),
    }
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_pentrace",
        args=[pl.col(_response(t)).cast(pl.Float64), *t.exprs],
        kwargs=kwargs,
        returns_scalar=True,
    )
