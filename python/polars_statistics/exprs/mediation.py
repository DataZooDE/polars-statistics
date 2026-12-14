"""Causal mediation analysis expressions (``mediate``, ``mediate_summary``),
backed by ``anofox_regression::solvers::mediation`` (the linear case of R's
``mediation::mediate``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def _as_expr(e: pl.Expr | str) -> pl.Expr:
    return pl.col(e) if isinstance(e, str) else e


def _mediate_call(
    function_name: str,
    y: pl.Expr | str,
    m: pl.Expr | str,
    x: pl.Expr | str,
    covariates: tuple,
    method: str,
    boot_ci: str,
    n_sims: int,
    seed: int,
    conf_level: float,
    treat_value: float,
    control_value: float,
) -> pl.Expr:
    method = str(method).lower()
    if method not in ("bootstrap", "sobel", "quasi_bayesian"):
        raise ValueError(
            f"method must be 'bootstrap', 'sobel' or 'quasi_bayesian', got {method!r}"
        )
    boot_ci = str(boot_ci).lower()
    if boot_ci not in ("percentile", "bca"):
        raise ValueError(f"boot_ci must be 'percentile' or 'bca', got {boot_ci!r}")
    if n_sims < 2:
        raise ValueError(f"n_sims must be >= 2, got {n_sims}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level}")
    if treat_value == control_value:
        raise ValueError("treat_value and control_value must differ")
    args = [_as_expr(e).cast(pl.Float64) for e in (y, m, x, *covariates)]
    return register_plugin_function(
        plugin_path=LIB,
        function_name=function_name,
        args=args,
        kwargs={
            "method": method,
            "boot_ci": boot_ci,
            "n_sims": int(n_sims),
            "seed": int(seed),
            "conf_level": float(conf_level),
            "treat_value": float(treat_value),
            "control_value": float(control_value),
        },
        returns_scalar=True,
    )


def mediate(
    y: pl.Expr | str,
    m: pl.Expr | str,
    x: pl.Expr | str,
    *covariates: pl.Expr | str,
    method: Literal["bootstrap", "sobel", "quasi_bayesian"] = "bootstrap",
    boot_ci: Literal["percentile", "bca"] = "percentile",
    n_sims: int = 1000,
    seed: int = 42,
    conf_level: float = 0.95,
    treat_value: float = 1.0,
    control_value: float = 0.0,
) -> pl.Expr:
    """Causal mediation analysis for linear models, as R's ``mediation::mediate``.

    Fits the mediator model ``M ~ X + C`` (``a``) and the outcome model
    ``Y ~ X + M + C`` (``b``, ``c_prime``) on the same complete rows. With
    ``delta = treat_value - control_value``: ACME ``a b delta`` (indirect
    effect), ADE ``c_prime delta`` (direct effect), total effect and the
    proportion mediated ``ACME / total``. Works with ``group_by`` / ``.over``.

    Parameters
    ----------
    y : pl.Expr or str
        Outcome.
    m : pl.Expr or str
        Mediator.
    x : pl.Expr or str
        Treatment (binary or continuous).
    *covariates : pl.Expr or str
        Pre-treatment covariates in both models.
    method : {"bootstrap", "sobel", "quasi_bayesian"}, default "bootstrap"
        Case-resampling bootstrap (``mediate(boot=TRUE)``), delta-method
        (Sobel) inference, or ``mediate``'s quasi-Bayesian Monte Carlo.
    boot_ci : {"percentile", "bca"}, default "percentile"
        Bootstrap interval (``boot.ci.type``).
    n_sims : int, default 1000
        Resamples / draws.
    seed : int, default 42
        Seed of the generator (results are reproducible).
    conf_level : float, default 0.95
        Interval level.
    treat_value, control_value : float, default 1.0 / 0.0
        The treatment contrast (``treat.value`` / ``control.value``).

    Returns
    -------
    pl.Expr
        Struct with, for each effect ``acme``, ``ade``, ``total`` and
        ``prop_mediated``: the estimate and ``{effect}_std_error``,
        ``{effect}_statistic`` (Sobel only; NaN otherwise),
        ``{effect}_p_value``, ``{effect}_ci_lower``, ``{effect}_ci_upper``;
        then ``a``, ``b``, ``c_prime``, ``r_squared_mediator``,
        ``r_squared_outcome``, ``n_observations``, ``n_sims``.

    Notes
    -----
    Point estimates match ``mediation::mediate`` exactly; resampling
    intervals use this library's seeded generator and agree with R within
    simulation error.

    Examples
    --------
    >>> import polars_statistics as ps
    >>> df.select(ps.mediate("y", "m", "treat", "age", method="sobel").alias("med"))
    """
    return _mediate_call(
        "pl_mediate", y, m, x, covariates, method, boot_ci, n_sims, seed, conf_level,
        treat_value, control_value,
    )


def mediate_summary(
    y: pl.Expr | str,
    m: pl.Expr | str,
    x: pl.Expr | str,
    *covariates: pl.Expr | str,
    method: Literal["bootstrap", "sobel", "quasi_bayesian"] = "bootstrap",
    boot_ci: Literal["percentile", "bca"] = "percentile",
    n_sims: int = 1000,
    seed: int = 42,
    conf_level: float = 0.95,
    treat_value: float = 1.0,
    control_value: float = 0.0,
) -> pl.Expr:
    """Mediation effects table in tidy format.

    Parameters
    ----------
    y, m, x, covariates, method, boot_ci, n_sims, seed, conf_level, treat_value, control_value
        See :func:`mediate`.

    Returns
    -------
    pl.Expr
        List of structs (``acme``, ``ade``, ``total``, ``prop_mediated``)
        with ``term``, ``estimate``, ``std_error``, ``statistic``,
        ``p_value``, ``ci_lower``, ``ci_upper``.

    Examples
    --------
    >>> df.select(ps.mediate_summary("y", "m", "treat").alias("s")).explode("s").unnest("s")
    """
    return _mediate_call(
        "pl_mediate_summary", y, m, x, covariates, method, boot_ci, n_sims, seed, conf_level,
        treat_value, control_value,
    )
