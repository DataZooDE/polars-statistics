"""Time-series diagnostics as Polars expressions: ACF / PACF, portmanteau tests, Durbin-Watson."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent


def _finite(x: pl.Expr | str) -> pl.Expr:
    """Cast to Float64 and keep finite values only."""
    if isinstance(x, str):
        x = pl.col(x)
    x = x.cast(pl.Float64)
    return x.filter(x.is_finite())


def _lag_lit(value: int | None, name: str, minimum: int) -> pl.Expr:
    if value is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return pl.lit(value, dtype=pl.UInt32)


def acf(x: pl.Expr | str, max_lag: int | None = None) -> pl.Expr:
    """
    Sample autocorrelation function.

    Matches R's ``acf(x, lag.max = max_lag, plot = FALSE)``:
    ``r_k = sum_t (x_t - m)(x_{t+k} - m) / sum_t (x_t - m)^2``. Works with
    ``group_by`` and ``over`` (one series per group, in row order).

    Parameters
    ----------
    x : pl.Expr or str
        The series, in time order.
    max_lag : int, optional
        Largest lag (``< n``). ``None`` (default) uses R's default
        ``floor(10 * log10(n))``, capped at ``n - 1``.

    Returns
    -------
    pl.Expr
        Expression returning struct{lags: list[u32], values: list[f64],
        conf_bound: f64, n: u32}: the lags ``0..=max_lag``, the
        autocorrelations (``values[0] == 1``), the white-noise bound
        ``qnorm(0.975) / sqrt(n)`` drawn by R's ``plot.acf`` and the series
        length.

    Notes
    -----
    Non-finite values are dropped first, which closes the gaps in the
    series. Fewer than 2 observations or ``max_lag >= n`` give empty lists.

    Raises
    ------
    ValueError
        If ``max_lag`` is negative.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": [0.3, 1.1, 0.8, 1.9, 1.2, 2.4, 1.8, 2.9, 2.2, 3.1]})
    >>> df.select(ps.acf("x", max_lag=3).alias("acf")).unnest("acf")
    """
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_acf",
        args=[_finite(x), _lag_lit(max_lag, "max_lag", 0)],
        returns_scalar=True,
    )


def pacf(x: pl.Expr | str, max_lag: int | None = None) -> pl.Expr:
    """
    Sample partial autocorrelation function.

    Matches R's ``pacf(x, lag.max = max_lag, plot = FALSE)`` (Durbin-Levinson
    recursion on the sample autocorrelations). Works with ``group_by`` and
    ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        The series, in time order.
    max_lag : int, optional
        Largest lag (``1 <= max_lag < n``). ``None`` (default) uses R's
        default ``floor(10 * log10(n))``, capped at ``n - 1``.

    Returns
    -------
    pl.Expr
        Expression returning struct{lags: list[u32], values: list[f64],
        conf_bound: f64, n: u32} with lags ``1..=max_lag`` (no lag 0, as R).

    Notes
    -----
    Non-finite values are dropped first. Fewer than 2 observations or
    ``max_lag >= n`` give empty lists.

    Raises
    ------
    ValueError
        If ``max_lag`` is less than 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"x": [0.3, 1.1, 0.8, 1.9, 1.2, 2.4, 1.8, 2.9, 2.2, 3.1]})
    >>> df.select(ps.pacf("x", max_lag=3).alias("pacf")).unnest("pacf")
    """
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_pacf",
        args=[_finite(x), _lag_lit(max_lag, "max_lag", 1)],
        returns_scalar=True,
    )


def _portmanteau(name: str, x: pl.Expr | str, lag: int, fitdf: int) -> pl.Expr:
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag!r}")
    if not 0 <= fitdf < lag:
        raise ValueError(f"fitdf must satisfy 0 <= fitdf < lag, got fitdf={fitdf!r}, lag={lag!r}")
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=[_finite(x), pl.lit(lag, dtype=pl.UInt32), pl.lit(fitdf, dtype=pl.UInt32)],
        returns_scalar=True,
    )


def ljung_box(x: pl.Expr | str, lag: int = 1, fitdf: int = 0) -> pl.Expr:
    """
    Ljung-Box portmanteau test for autocorrelation.

    Matches R's ``Box.test(x, lag = lag, type = "Ljung-Box", fitdf = fitdf)``:
    ``Q = n (n + 2) sum_{k=1}^{lag} r_k^2 / (n - k)``, compared with a
    chi-squared distribution on ``lag - fitdf`` degrees of freedom. Works
    with ``group_by`` and ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        The series (e.g. model residuals), in time order.
    lag : int, default 1
        Number of autocorrelation lags summed (``< n``).
    fitdf : int, default 0
        Degrees of freedom to subtract, e.g. ``p + q`` when testing the
        residuals of an ARMA(p, q) fit.

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, df: f64, p_value: f64}.

    Notes
    -----
    Non-finite values are dropped first. ``lag >= n`` gives NaN.

    Raises
    ------
    ValueError
        If ``lag < 1`` or not ``0 <= fitdf < lag``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"e": [0.3, -1.1, 0.8, 1.9, -1.2, 0.4, -0.8, 0.9, 0.2, -0.1]})
    >>> df.select(ps.ljung_box("e", lag=3).alias("lb")).unnest("lb")
    """
    return _portmanteau("pl_ljung_box", x, lag, fitdf)


def box_pierce(x: pl.Expr | str, lag: int = 1, fitdf: int = 0) -> pl.Expr:
    """
    Box-Pierce portmanteau test for autocorrelation.

    Matches R's ``Box.test(x, lag = lag, type = "Box-Pierce", fitdf = fitdf)``:
    ``Q = n sum_{k=1}^{lag} r_k^2`` against chi-squared on ``lag - fitdf``
    degrees of freedom. Works with ``group_by`` and ``over``.

    Parameters
    ----------
    x : pl.Expr or str
        The series (e.g. model residuals), in time order.
    lag : int, default 1
        Number of autocorrelation lags summed (``< n``).
    fitdf : int, default 0
        Degrees of freedom to subtract (fitted ARMA parameters).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, df: f64, p_value: f64}.

    Notes
    -----
    Non-finite values are dropped first. ``lag >= n`` gives NaN.

    Raises
    ------
    ValueError
        If ``lag < 1`` or not ``0 <= fitdf < lag``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"e": [0.3, -1.1, 0.8, 1.9, -1.2, 0.4, -0.8, 0.9, 0.2, -0.1]})
    >>> df.select(ps.box_pierce("e", lag=3).alias("bp")).unnest("bp")
    """
    return _portmanteau("pl_box_pierce", x, lag, fitdf)


def durbin_watson_test(
    residuals: pl.Expr | str,
    *x: pl.Expr | str,
    alternative: Literal["greater", "less", "two-sided"] = "greater",
    exact: bool | None = None,
    with_intercept: bool = True,
) -> pl.Expr:
    """
    Durbin-Watson test for autocorrelation of regression residuals.

    Matches R's ``lmtest::dwtest``: the statistic
    ``DW = sum (e_t - e_{t-1})^2 / sum e_t^2`` with an exact p-value (Imhof's
    method on the eigenvalues of ``M A M``, ``M`` the residual-maker of the
    design matrix) or the normal approximation. Works with ``group_by`` and
    ``over``.

    Parameters
    ----------
    residuals : pl.Expr or str
        OLS residuals of the fitted model, in time order.
    *x : pl.Expr or str
        Regressor columns of the fitted model (the design matrix without the
        intercept column when ``with_intercept=True``). The p-value depends on
        the design, so pass the same regressors the residuals came from.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        ``"greater"`` tests for positive autocorrelation (dwtest's default),
        ``"less"`` for negative.
    exact : bool, optional
        ``True`` forces the exact p-value, ``False`` the normal approximation.
        ``None`` (default) is exact when ``n < 100``, as dwtest. Unlike
        dwtest's 15-term Pan series, the exact p-value is computed by Imhof's
        integral, so it stays within ``[0, 1]``.
    with_intercept : bool, default True
        Prepend a column of ones to the design matrix (the model had an
        intercept).

    Returns
    -------
    pl.Expr
        Expression returning struct{statistic: f64, p_value: f64}.

    Notes
    -----
    Rows where the residual or any regressor is non-finite are dropped.
    With no design column, a rank-deficient design, at least as many design
    columns as rows, or all-zero residuals the result is NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({
    ...     "t": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ...     "e": [0.5, 0.7, 0.2, -0.3, -0.6, -0.4, 0.1, -0.2],
    ... })
    >>> df.select(ps.durbin_watson_test("e", "t").alias("dw")).unnest("dw")
    """
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(
            f"alternative must be 'greater', 'less' or 'two-sided', got {alternative!r}"
        )
    cols = [residuals, *x]
    exprs = [(pl.col(c) if isinstance(c, str) else c).cast(pl.Float64) for c in cols]
    keep = pl.all_horizontal([e.is_finite() for e in exprs])
    clean = [e.filter(keep) for e in exprs]
    return register_plugin_function(
        plugin_path=LIB,
        function_name="pl_durbin_watson_test",
        args=[
            clean[0],
            pl.lit(alternative, dtype=pl.String),
            pl.lit(exact, dtype=pl.Boolean),
            pl.lit(with_intercept, dtype=pl.Boolean),
            *clean[1:],
        ],
        returns_scalar=True,
    )
