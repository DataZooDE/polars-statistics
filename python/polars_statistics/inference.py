"""Inference helpers on an estimate and its covariance (no data needed)."""

from __future__ import annotations

from typing import Any

from polars_statistics._polars_statistics import _wald_test


def wald_test(
    beta: Any,
    vcov: Any,
    contrast: Any,
    rhs: Any = None,
    df_residual: float | None = None,
) -> dict:
    """Wald test of the linear hypothesis ``H0: C beta = r``.

    ``W = (C b - r)' (C V C')^-1 (C b - r)`` on ``q = rows(C)`` degrees of
    freedom, referred to chi-square(q), or as ``F = W / q`` to
    ``F(q, df_residual)`` when ``df_residual`` is given (as
    ``car::linearHypothesis``; anofox-regression ``wald_test``). Any estimate
    and covariance qualify, e.g. a model's coefficients with a robust,
    cluster-robust (``cluster_vcov``) or bootstrap covariance.

    Parameters
    ----------
    beta : array-like of shape (p,)
        Estimate (include the intercept if ``vcov`` does).
    vcov : array-like of shape (p, p)
        Covariance of ``beta``.
    contrast : array-like of shape (q, p) or (p,)
        Contrast matrix ``C``; a 1-D array is one hypothesis.
    rhs : array-like of shape (q,), optional
        Right-hand side ``r`` (default 0).
    df_residual : float, optional
        Residual degrees of freedom for an F test (estimated dispersion).

    Returns
    -------
    dict
        ``statistic`` (Wald chi-square ``W``), ``df`` (``q``), ``p_value``,
        ``f_statistic`` (``W / q``, or ``None``) and ``df_residual``.

    Examples
    --------
    >>> import numpy as np, polars_statistics as ps
    >>> m = ps.Logistic().fit(X, y)
    >>> b = np.r_[m.intercept, m.coefficients]
    >>> ps.wald_test(b, m.vcov(), [[0, 1, -1]])            # beta1 = beta2
    """
    # numpy is an optional dependency: import it here so that importing
    # polars_statistics works without it.
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover - exercised by the no-numpy CI job
        raise ImportError("wald_test needs numpy: pip install 'polars-statistics[numpy]'") from e

    c = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
    r = None if rhs is None else np.atleast_1d(np.asarray(rhs, dtype=np.float64))
    return _wald_test(
        np.ascontiguousarray(beta, dtype=np.float64).ravel(),
        np.ascontiguousarray(vcov, dtype=np.float64),
        np.ascontiguousarray(c),
        r,
        None if df_residual is None else float(df_residual),
    )
