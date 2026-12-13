# Time-Series Diagnostics

Autocorrelation functions, portmanteau tests and the Durbin-Watson test for time series and
regression residuals. New in 0.10.0 (anofox-statistics 0.10 `timeseries` module).

All functions read the series in **row order** and work in `select`, `group_by().agg()` (one
series per group) and `over()`. Non-finite values are dropped first, which closes the gaps in
the series — fill or interpolate missing values beforehand if their position matters.

> **Validation:** every function is validated against R (`acf`, `pacf`, `Box.test`,
> `lmtest::dwtest`) on the upstream reference data.

## `acf`

Sample autocorrelation function, matching R's `acf(x, lag.max = max_lag, plot = FALSE)`.

```python
ps.acf(
    x: Union[pl.Expr, str],
    max_lag: int | None = None,  # None: R's default floor(10 * log10(n)), capped at n - 1
) -> pl.Expr
```

**Returns:** `Struct{lags: List[UInt32], values: List[Float64], conf_bound: Float64, n: UInt32}`
— see [ACF Output](../outputs.md#acf-output). `lags` are `0..=max_lag` (`values[0] == 1`);
`conf_bound` is the white-noise bound `qnorm(0.975) / sqrt(n)` drawn by R's `plot.acf`.
Fewer than 2 observations or `max_lag >= n` give empty lists.

**Validation:** R `acf` on 4 series: autocorrelations to 1e-13, bound to 1e-15.

```python
out = df.select(ps.acf("y", max_lag=12).alias("acf")).unnest("acf")
# One row per lag
out.explode("lags", "values")
```

---

## `pacf`

Sample partial autocorrelation function (Durbin-Levinson recursion), matching R's
`pacf(x, lag.max = max_lag, plot = FALSE)`.

```python
ps.pacf(
    x: Union[pl.Expr, str],
    max_lag: int | None = None,  # 1 <= max_lag < n
) -> pl.Expr
```

**Returns:** same struct as [`acf`](#acf), with `lags` `1..=max_lag` (no lag 0, as R).

**Validation:** R `pacf` on 4 series to 1e-12.

---

## `ljung_box`

Ljung-Box portmanteau test, matching R's `Box.test(x, lag, type = "Ljung-Box", fitdf)`:
`Q = n (n + 2) Σ_{k=1}^{lag} r_k² / (n - k)` against χ² with `lag - fitdf` degrees of freedom.

```python
ps.ljung_box(
    x: Union[pl.Expr, str],
    lag: int = 1,
    fitdf: int = 0,  # e.g. p + q for the residuals of an ARMA(p, q) fit
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, df: Float64, p_value: Float64}` — see
[Portmanteau Test Output](../outputs.md#portmanteau-test-output).

**Null hypothesis:** the series is white noise up to lag `lag` (no autocorrelation).

**Validation:** R `Box.test` on 4 series for `lag` ∈ {1, 5, 10}, `fitdf` ∈ {0, 1, 2}: to 1e-12.

```python
# Residual check of an ARMA(1, 1) fit, per series
df.group_by("series").agg(ps.ljung_box("resid", lag=10, fitdf=2).alias("lb"))
```

---

## `box_pierce`

Box-Pierce portmanteau test, matching R's `Box.test(x, lag, type = "Box-Pierce", fitdf)`:
`Q = n Σ_{k=1}^{lag} r_k²`.

```python
ps.box_pierce(
    x: Union[pl.Expr, str],
    lag: int = 1,
    fitdf: int = 0,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, df: Float64, p_value: Float64}` — as
[`ljung_box`](#ljung_box), which has better small-sample behaviour.

---

## `durbin_watson_test`

Durbin-Watson test for first-order autocorrelation of regression residuals with an **exact**
p-value, matching R's `lmtest::dwtest`.

```python
ps.durbin_watson_test(
    residuals: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],          # regressors of the fitted model
    alternative: str = "greater",     # "greater" (positive autocorr.), "less", "two-sided"
    exact: bool | None = None,        # None: exact when n < 100, as dwtest
    with_intercept: bool = True,      # prepend a column of ones to the design
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}` with
`DW = Σ (e_t - e_{t-1})² / Σ e_t²`.

The p-value depends on the design matrix, so pass the regressors the residuals came from.
The exact p-value integrates Imhof's formula over the eigenvalues of `M A M` (`M` the
residual-maker of the design); unlike dwtest's 15-term Pan series it stays within `[0, 1]`.
`exact=False` uses the normal approximation. Rows with a non-finite residual or regressor are
dropped; a rank-deficient design or all-zero residuals give NaN.

**Validation:** `lmtest::dwtest` on 12 designs (with and without intercept, 1-3 regressors,
n < 100 and ≥ 100, forced exact / approximate) × 3 alternatives: statistic to 1e-12, p-value
to 1e-6; exact p-values also against Imhof's formula with `stats::integrate` (1e-6), including
one case where dwtest's series fails and R falls back to the normal approximation.

```python
# `resid` holds the OLS residuals of y ~ x1 + x2 (with intercept), in time order
df.select(ps.durbin_watson_test("resid", "x1", "x2").alias("dw")).unnest("dw")

# Per group, two-sided
df.group_by("g").agg(
    ps.durbin_watson_test("resid", "x1", "x2", alternative="two-sided").alias("dw")
)
```

---

## See Also

- [Forecast Comparison](forecast.md) - Diebold-Mariano, SPA and MCS tests on forecast errors
- [Regression Diagnostics](../regression/diagnostics.md) - residual diagnostics of fitted models
- [Effect Sizes & Bootstrap CIs](effect-sizes.md) - block-bootstrap confidence intervals for dependent data
