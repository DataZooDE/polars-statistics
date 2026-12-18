"""rms-style resampling validation of a model: ``rms_validate`` (``validate``),
``rms_calibrate`` (``calibrate``), ``rms_calibrate_cph`` (``calibrate.cph``,
KM method) and ``rms_bootcov`` (``bootcov``), backed by
``anofox_regression::validation``.

Each refits the model on every resample of the complete cases. Resamples are
drawn from ``seed`` (SplitMix64, not R's generator) or replayed from explicit
0-based row indices (``indices``, or ``perm`` for cross-validation), which
reproduces R's results exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl
from polars.plugins import register_plugin_function

from polars_statistics.formula.model_terms import Terms

LIB = Path(__file__).parent.parent

Method = Literal["boot", "crossvalidation", ".632"]


def _terms(formula: str | Terms, what: str) -> Terms:
    t = Terms.from_formula(formula) if isinstance(formula, str) else formula
    if not isinstance(t, Terms):
        raise TypeError(f"{what}: expected a formula string or ps.Terms, got {type(formula)!r}")
    return t


def _model(model: str, what: str) -> str:
    m = str(model).lower()
    if m not in ("ols", "logistic"):
        raise ValueError(f"{what}: model must be 'ols' or 'logistic', got {model!r}")
    return m


def _resample(
    method: str,
    B: int,
    seed: int,
    indices: Sequence[Sequence[int]] | None,
    perm: Sequence[int] | None,
    what: str,
) -> dict[str, Any]:
    if method not in ("boot", "crossvalidation", ".632"):
        raise ValueError(
            f"{what}: method must be 'boot', 'crossvalidation' or '.632', got {method!r}"
        )
    if isinstance(B, bool) or int(B) < 1:
        raise ValueError(f"{what}: B must be a positive integer, got {B!r}")
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"{what}: seed must be a non-negative integer, got {seed!r}")
    out: dict[str, Any] = {"method": method, "b": int(B), "seed": int(seed)}
    if indices is not None:
        if method == "crossvalidation":
            raise ValueError(f"{what}: use perm= for cross-validation, not indices=")
        out["indices"] = [[int(i) for i in s] for s in indices]
    if perm is not None:
        if method != "crossvalidation":
            raise ValueError(f"{what}: perm= is for method='crossvalidation'")
        out["perm"] = [int(i) for i in perm]
    return out


def _response(t: Terms, what: str) -> pl.Expr:
    if t.response is None:
        raise ValueError(f"{what}: the formula needs a response, e.g. 'y ~ rcs(x, 4) + z'")
    return pl.col(t.response).cast(pl.Float64)


def _plugin(name: str, args: list[pl.Expr], kwargs: dict[str, Any]) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB, function_name=name, args=args, kwargs=kwargs, returns_scalar=True
    )


def rms_validate(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    method: Method = "boot",
    B: int = 40,
    seed: int = 1,
    indices: Sequence[Sequence[int]] | None = None,
    perm: Sequence[int] | None = None,
) -> pl.Expr:
    """Resampling validation of a model's performance, as ``rms::validate``.

    Refits the model on every resample and estimates how optimistic each
    performance index of the full-data fit is: ``optimism = training − test``
    averaged over resamples, ``corrected = original − optimism``.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response.
    model : {"ols", "logistic"}, default "ols"
    method : {"boot", "crossvalidation", ".632"}, default "boot"
        Efron's optimism bootstrap, ``B``-fold cross-validation, or the .632
        bootstrap.
    B : int, default 40
        Number of resamples (folds for cross-validation).
    seed : int, default 1
        Seed of the draws.
    indices : list of list of int, optional
        Explicit bootstrap / .632 samples (0-based rows of the complete
        cases), e.g. to replay R's draws.
    perm : list of int, optional
        Explicit row permutation for cross-validation.

    Returns
    -------
    pl.Expr
        Struct with parallel lists ``index`` (logistic: ``Dxy``, ``R2``,
        ``Intercept``, ``Slope``, ``Emax``, ``D``, ``U``, ``Q``, ``B``, ``g``,
        ``gp``; OLS: ``R-square``, ``MSE``, ``g``, ``Intercept``,
        ``Slope``), ``original``, ``training``, ``test``, ``optimism``,
        ``corrected``, ``n`` (successful resamples); scalars ``failed`` and
        ``n_observations``.

    Examples
    --------
    >>> v = df.select(ps.rms_validate("y ~ rcs(age, 4) + sex", model="logistic", B=200).alias("v"))
    """
    what = "rms_validate"
    t = _terms(formula, what)
    kwargs = {"model": _model(model, what), **_resample(method, B, seed, indices, perm, what)}
    return _plugin("pl_rms_validate", [_response(t, what), *t.exprs], kwargs)


def rms_calibrate(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    predy: Sequence[float] | None = None,
    method: Method = "boot",
    B: int = 40,
    seed: int = 1,
    indices: Sequence[Sequence[int]] | None = None,
    perm: Sequence[int] | None = None,
) -> pl.Expr:
    """Resampling-corrected calibration curve, as ``rms::calibrate``.

    The apparent calibration curve (a lowess smooth of the observed against
    the predicted response or probability) and its optimism-corrected version
    at the predicted values ``predy``.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response.
    model : {"ols", "logistic"}, default "ols"
    predy : sequence of float, optional
        Predicted values to evaluate the curve at (default: rms's grid over
        the range of the predictions).
    method, B, seed, indices, perm
        As in :func:`rms_validate`.

    Returns
    -------
    pl.Expr
        Struct with parallel lists ``predy``, ``calibrated_orig``,
        ``calibrated_corrected``, ``optimism``, ``n``; scalars
        ``mean_abs_error``, ``mean_squared_error``, ``quantile90_abs_error``
        (of the corrected curve against the identity) and ``n_observations``.
    """
    what = "rms_calibrate"
    t = _terms(formula, what)
    kwargs: dict[str, Any] = {
        "model": _model(model, what),
        **_resample(method, B, seed, indices, perm, what),
    }
    if predy is not None:
        kwargs["predy"] = [float(v) for v in predy]
    return _plugin("pl_rms_calibrate", [_response(t, what), *t.exprs], kwargs)


def rms_calibrate_cph(
    time: pl.Expr | str,
    event: pl.Expr | str,
    formula: str | Terms,
    *,
    u: float,
    m: int = 50,
    cuts: Sequence[float] | None = None,
    method: Method = "boot",
    B: int = 40,
    seed: int = 1,
    indices: Sequence[Sequence[int]] | None = None,
    perm: Sequence[int] | None = None,
    eps: float = 1e-4,
    max_iter: int = 10,
) -> pl.Expr:
    """Calibration of a Cox model's predicted survival at time ``u``, as
    ``rms::calibrate(cph_fit, cmethod = "KM")``.

    Groups the observations by predicted survival at ``u`` (``m`` per group,
    or by ``cuts``) and compares each group's mean prediction with its
    Kaplan–Meier estimate, correcting the difference for optimism by
    resampling.

    Parameters
    ----------
    time, event : pl.Expr or str
        Follow-up time and event indicator (0 / 1).
    formula : str or Terms
        The predictors, e.g. ``"~ age + sex"`` (a response is ignored).
    u : float
        Time at which survival is calibrated.
    m : int, default 50
        Observations per group.
    cuts : sequence of float, optional
        Explicit cut points of predicted survival.
    method, B, seed, indices, perm
        As in :func:`rms_validate`.
    eps, max_iter : float, int
        Cox fit convergence (defaults of ``rms::cph``: 1e-4 and 10).

    Returns
    -------
    pl.Expr
        Struct with parallel lists per group — ``mean_predicted``, ``km``,
        ``km_corrected``, ``std_err``, ``index_orig`` (KM − predicted),
        ``training``, ``test``, ``optimism``, ``corrected``, ``n`` — plus
        ``cuts`` and ``n_observations``.
    """
    what = "rms_calibrate_cph"
    t = _terms(formula, what)
    if not (float(u) > 0):
        raise ValueError(f"{what}: u must be positive, got {u!r}")
    if int(m) < 1 or int(max_iter) < 1 or not (float(eps) > 0):
        raise ValueError(f"{what}: m and max_iter must be >= 1 and eps positive")
    kwargs: dict[str, Any] = {
        "u": float(u),
        "m": int(m),
        "eps": float(eps),
        "max_iter": int(max_iter),
        **_resample(method, B, seed, indices, perm, what),
    }
    if cuts is not None:
        kwargs["cuts"] = [float(c) for c in cuts]
    col = lambda e: pl.col(e) if isinstance(e, str) else e  # noqa: E731
    args = [col(time).cast(pl.Float64), col(event).cast(pl.Float64), *t.exprs]
    return _plugin("pl_rms_calibrate_cph", args, kwargs)


def rms_bootcov(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    B: int = 200,
    seed: int = 1,
    indices: Sequence[Sequence[int]] | None = None,
    cluster: pl.Expr | str | None = None,
    level: float = 0.95,
) -> pl.Expr:
    """Bootstrap covariance of a model's coefficients, as ``rms::bootcov``.

    Refits the model on ``B`` bootstrap samples of the rows, or of whole
    clusters with ``cluster=`` (cluster-robust), and returns the covariance
    of the replicates with percentile intervals.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response.
    model : {"ols", "logistic"}, default "ols"
    B : int, default 200
        Number of bootstrap samples.
    seed : int, default 1
        Seed of the draws.
    indices : list of list of int, optional
        Explicit samples (0-based rows of the complete cases).
    cluster : pl.Expr or str, optional
        Cluster identifier: resample whole clusters.
    level : float, default 0.95
        Level of the percentile intervals.

    Returns
    -------
    pl.Expr
        Struct: ``coefficients`` (full-data fit), ``boot_mean``, ``se``,
        ``lower``, ``upper`` (percentile intervals), intercept first in
        design order; ``vcov`` (list of rows, divisor B − 1), ``failed`` and
        ``n_observations``. Pass ``vcov`` to :func:`wald_anova_from_fit` for
        bootstrap Wald tests.
    """
    what = "rms_bootcov"
    t = _terms(formula, what)
    if not (0.0 < level < 1.0):
        raise ValueError(f"{what}: level must be in (0, 1), got {level}")
    rs = _resample("boot", B, seed, indices, None, what)
    kwargs: dict[str, Any] = {
        "model": _model(model, what),
        "b": rs["b"],
        "seed": rs["seed"],
        "cluster": cluster is not None,
        "level": float(level),
    }
    if "indices" in rs:
        kwargs["indices"] = rs["indices"]
    args = [_response(t, what), *t.exprs]
    if cluster is not None:
        c = pl.col(cluster) if isinstance(cluster, str) else cluster
        args.append(c.cast(pl.String).rank("dense").cast(pl.Float64))
    return _plugin("pl_rms_bootcov", args, kwargs)
