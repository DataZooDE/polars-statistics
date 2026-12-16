"""Embedding drift between a reference and a current sample of vectors.

Wraps the embedding measures of anofox-statistics 0.10.1's ``drift`` module (a port of
evidently's ``embeddings_drift``, validated against R):

* :func:`embedding_distance_drift`: a distance between the two mean embeddings;
* :func:`embedding_ratio_drift`: the share of components that drift;
* :func:`embedding_mmd_drift`: the squared maximum mean discrepancy;
* :func:`embedding_mmd_bandwidth`: the Gaussian kernel bandwidth of the MMD.

Conventions
-----------
* An embedding sample is either one ``List(f64)`` / ``Array(f64, d)`` column or a list
  of ``d`` numeric columns. Rows with a missing or NaN value are dropped.
* The reference comes first, the current sample second (two columns, or two lists of
  columns, of any lengths), or one sample plus ``is_reference=`` (a boolean mask; rows
  where it is true are the reference): ``df.select(ps.embedding_mmd_drift("emb",
  is_reference=pl.col("period") == "ref"))``.
* Each function returns ``Struct{method, score, threshold, drifted}`` (the bandwidth
  helper ``Struct{bandwidth}``); invalid data gives a NaN score and a null decision.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Union

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

Embedding = Union[str, pl.Expr, Sequence[Union[str, pl.Expr]]]
Metric = Literal["euclidean", "cosine", "cityblock", "chebyshev"]


def _col(x: pl.Expr | str) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def _matrix(x: Embedding) -> list[pl.Expr]:
    if isinstance(x, (str, pl.Expr)):
        return [_col(x)]
    cols = [_col(c) for c in x]
    if not cols:
        raise ValueError("an embedding needs at least one column")
    return cols


def _samples(
    reference: Embedding, current: Embedding | None, is_reference: pl.Expr | str | None
) -> tuple[list[pl.Expr], list[pl.Expr]]:
    ref = _matrix(reference)
    if is_reference is not None:
        if current is not None:
            raise ValueError("pass either current or is_reference, not both")
        mask = _col(is_reference).cast(pl.Boolean)
        return [c.filter(mask) for c in ref], [c.filter(~mask) for c in ref]
    if current is None:
        raise ValueError("current is required unless is_reference is given")
    cur = _matrix(current)
    return ref, cur


def _plugin(
    name: str,
    reference: Embedding,
    current: Embedding | None,
    is_reference: pl.Expr | str | None,
    kwargs: dict[str, Any],
) -> pl.Expr:
    ref, cur = _samples(reference, current, is_reference)
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=[*ref, *cur],
        kwargs={"n_reference_inputs": len(ref), **kwargs},
        returns_scalar=True,
    )


def _threshold(threshold: float | str, n_bootstrap: int, quantile: float) -> dict[str, Any]:
    if isinstance(threshold, str):
        if threshold != "bootstrap":
            raise ValueError(f"threshold must be a number or 'bootstrap', got {threshold!r}")
        if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")
        if isinstance(quantile, bool) or not (0.0 <= quantile <= 1.0):
            raise ValueError(f"quantile must be in [0, 1], got {quantile!r}")
        return {
            "bootstrap": True,
            "threshold": 0.0,
            "n_bootstrap": n_bootstrap,
            "quantile": float(quantile),
        }
    if isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(f"threshold must be a finite number or 'bootstrap', got {threshold!r}")
    return {"bootstrap": False, "threshold": float(threshold)}


def _seed(seed: int | None) -> int | None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def embedding_distance_drift(
    reference: Embedding,
    current: Embedding | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    metric: Metric = "euclidean",
    threshold: float | Literal["bootstrap"] = 0.2,
    n_bootstrap: int = 100,
    quantile: float = 0.95,
    seed: int | None = None,
) -> pl.Expr:
    """
    Embedding drift by the distance between the mean embeddings (evidently's
    ``distance`` method).

    Parameters
    ----------
    reference : str, pl.Expr or sequence of them
        Reference embeddings: one ``List(f64)`` / ``Array(f64, d)`` column or ``d``
        numeric columns (the long-form sample with ``is_reference``).
    current : str, pl.Expr or sequence of them, optional
        Current embeddings, in the same layout.
    is_reference : pl.Expr or str, optional
        Boolean mask splitting ``reference`` into the reference (true) and current
        (false) rows.
    metric : {"euclidean", "cosine", "cityblock", "chebyshev"}, default "euclidean"
        Distance between the two mean vectors (scipy's definitions).
    threshold : float or "bootstrap", default 0.2
        Drift when the distance exceeds it. ``"bootstrap"`` uses the ``quantile`` of
        the distance between two resamples of the reference (sizes ``m^2 / (m + n)``
        and ``m n / (m + n)``), over ``n_bootstrap`` resamples.
    n_bootstrap : int, default 100
    quantile : float, default 0.95
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    pl.Expr
        Struct{method: str ("distance"), score: f64, threshold: f64, drifted: bool}.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>> df = pl.DataFrame(
    ...     {
    ...         "emb": [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0], [0.9, 0.2]],
    ...         "ref": [True, True, False, False],
    ...     }
    ... )
    >>> df.select(ps.embedding_distance_drift("emb", is_reference="ref").alias("d")).unnest("d")
    """
    if metric not in ("euclidean", "cosine", "cityblock", "chebyshev"):
        raise ValueError(
            f"metric must be 'euclidean', 'cosine', 'cityblock' or 'chebyshev', got {metric!r}"
        )
    kw = {"metric": metric, "seed": _seed(seed), **_threshold(threshold, n_bootstrap, quantile)}
    return _plugin("pl_embedding_distance_drift", reference, current, is_reference, kw)


def embedding_ratio_drift(
    reference: Embedding,
    current: Embedding | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    component_test: str = "wasserstein",
    component_threshold: float | None = None,
    threshold: float = 0.2,
    seed: int | None = None,
) -> pl.Expr:
    """
    Embedding drift by the share of drifting components (evidently's ``ratio`` method).

    Each component is compared with :func:`column_drift` (``component_test``,
    ``component_threshold``); the score is the share of drifted components.

    Parameters
    ----------
    reference, current, is_reference
        As in :func:`embedding_distance_drift`.
    component_test : str, default "wasserstein"
        One of evidently's per-column tests (:data:`DRIFT_TESTS`), on numbers.
    component_threshold : float, optional
        Per-component threshold (default: the test's own, 0.1 for Wasserstein).
    threshold : float, default 0.2
        Drift when the share of drifted components exceeds it.
    seed : int, optional
        Seed of permutation-based component tests.

    Returns
    -------
    pl.Expr
        Struct{method: str ("ratio"), score: f64, threshold: f64, drifted: bool}.
    """
    from polars_statistics.exprs.drift import DRIFT_TESTS

    if component_test not in DRIFT_TESTS:
        raise ValueError(f"component_test must be one of {DRIFT_TESTS}, got {component_test!r}")
    if component_threshold is not None and (
        isinstance(component_threshold, bool) or not math.isfinite(component_threshold)
    ):
        raise ValueError(f"component_threshold must be finite, got {component_threshold!r}")
    if isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    kw = {
        "component_test": component_test,
        "component_threshold": None if component_threshold is None else float(component_threshold),
        "threshold": float(threshold),
        "seed": _seed(seed),
    }
    return _plugin("pl_embedding_ratio_drift", reference, current, is_reference, kw)


def embedding_mmd_drift(
    reference: Embedding,
    current: Embedding | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
    threshold: float | Literal["bootstrap"] = 0.015,
    n_bootstrap: int = 100,
    quantile: float = 0.05,
    seed: int | None = None,
) -> pl.Expr:
    """
    Embedding drift by the squared maximum mean discrepancy (evidently's ``mmd``
    method).

    The unbiased ``MMD^2`` with a Gaussian kernel whose bandwidth is the median
    heuristic (:func:`embedding_mmd_bandwidth`). At least two rows per sample.

    Parameters
    ----------
    reference, current, is_reference
        As in :func:`embedding_distance_drift`.
    threshold : float or "bootstrap", default 0.015
        Drift when ``MMD^2`` exceeds it. ``"bootstrap"`` uses the ``quantile`` of
        ``MMD^2`` between two resamples of the reference (evidently's rule).
    n_bootstrap : int, default 100
    quantile : float, default 0.05
    seed : int, optional

    Returns
    -------
    pl.Expr
        Struct{method: str ("mmd"), score: f64 (``max(MMD^2, 0)``), threshold: f64,
        drifted: bool}.
    """
    kw = {"seed": _seed(seed), **_threshold(threshold, n_bootstrap, quantile)}
    return _plugin("pl_embedding_mmd_drift", reference, current, is_reference, kw)


def embedding_mmd_bandwidth(
    reference: Embedding,
    current: Embedding | None = None,
    *,
    is_reference: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Gaussian kernel bandwidth of :func:`embedding_mmd_drift`.

    ``sqrt(median(d)^2 / 2)`` over the Euclidean distances between the reference and
    the current rows (at most 1000 rows of each).

    Parameters
    ----------
    reference, current, is_reference
        As in :func:`embedding_distance_drift`.

    Returns
    -------
    pl.Expr
        Struct{bandwidth: f64}. Invalid data gives NaN.
    """
    return _plugin("pl_embedding_mmd_bandwidth", reference, current, is_reference, {})
