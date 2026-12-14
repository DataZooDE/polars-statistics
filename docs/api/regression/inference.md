# Model Comparison & Heteroskedasticity

Expressions for comparing nested linear models, per-term ANOVA tables and tests of
constant error variance. All of them fit OLS on the rows that are complete (non-null,
finite) in every column, return one struct per group (`returns_scalar=True`) and give
NaN / null fields rather than an error when a fit is impossible, so they work inside
`group_by(...).agg(...)`.

Robust (HC / cluster) covariance matrices and prediction standard errors are methods of
the model classes — see [`OLS` / `WLS`](../classes/linear.md#prediction-standard-errors-robust-covariance-and-plot-data-ols-wls)
and [GLM classes](../classes/glm.md#prediction-standard-errors-predict_se).

---

## `nested_f_test`

F test of a reduced linear model against a full model that contains it — R
`anova(lm(y ~ reduced), lm(y ~ full))`.

```python
ps.nested_f_test(
    y: Union[pl.Expr, str],
    reduced: Sequence[Union[pl.Expr, str]] | Sequence[int],   # may be empty: intercept-only
    full: Sequence[Union[pl.Expr, str]],
    add_intercept: bool = True,
) -> pl.Expr
```

`F = ((RSS_r − RSS_f) / df1) / (RSS_f / df2)`, with `df1` the rank the full model adds and
`df2` the full model's residual degrees of freedom. Ranks are numerical, so aliased
columns add nothing (as R). The reduced design must lie in the column span of the full
design (checked numerically); otherwise every field is NaN / null. An empty `reduced`
gives the overall F test of the full model.

**Reduced model by index** (0.11.0): a sequence of `int` for `reduced` selects the reduced
model as 0-based positions in `full` (anofox-regression `nested_f_test_indices`), so the
models are nested by construction — `reduced=[0, 2], full=["x1", "x2", "x3", "x4"]` is
`anova(lm(y ~ x1 + x3), lm(y ~ x1 + x2 + x3 + x4))`. Out-of-range or repeated indices raise.

**Returns:** `Struct{f_statistic, df1, df2, p_value, rss_reduced, rss_full,
adj_r_squared_reduced, adj_r_squared_full, n_observations}` — see
[Nested F Test Output](../outputs.md#nested-f-test-output).

**Validation:** R 4.6.1 `anova()` and `summary()$adj.r.squared`, with and without an
intercept and with an aliased column: F / RSS / adjusted R² to 1e-9, p to 1e-8.

```python
df.group_by("region").agg(
    ps.nested_f_test("sales", reduced=["price"], full=["price", "promo", "season"]).alias("f")
).unnest("f")
```

---

## `anova_table`

Per-term ANOVA table of an OLS fit: sequential (type I, R `anova(lm(...))`) or partial
(type II, `car::Anova(fit, type = 2)`, models without interactions) sums of squares.

```python
ps.anova_table(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    anova_type: Literal["I", "II"] = "I",
    terms: Sequence[Sequence[int]] | None = None,   # group columns into terms
    term_names: Sequence[str] | None = None,
    add_intercept: bool = True,
    rank_tolerance: float = 1e-10,   # 0.11.0
) -> pl.Expr
```

`rank_tolerance` (0.11.0) is the relative rank tolerance of the QR fits: a column whose
pivot falls below it is aliased (`df = 0`).

Every F test uses the full model's residual mean square, so the type I sums of squares
add up to `TSS − RSS` and depend on the column order; type II is order-invariant. By
default each column is its own term (named after the column); `terms` groups columns —
e.g. the dummies of a factor — into one multi-df term (`[[0], [1, 2], [3]]`), named by
`term_names` (default `"term0"`, `"term1"`, ...). A term that adds no rank (aliased) has
`df = 0`, `sum_sq = 0` and NaN `F` / p-value (R drops such rows from `anova()`). Invalid
`terms` (not a partition of the columns) raise. Without an intercept the sums of squares
are uncentred, as R's `y ~ 0 + ...`.

**Returns:** `Struct{term, df, sum_sq, mean_sq, f_statistic, p_value` (lists, one entry per
term)`, residual_df, residual_sum_sq, residual_mean_sq, n_observations}` — see
[ANOVA Table Output](../outputs.md#anova-table-output).

**Validation:** R 4.6.1 `anova()` and car 3.1 `Anova(type = 2)`, including a two-column
factor term on `mtcars` (`mpg ~ wt + factor(cyl) + hp`): SS / F to 1e-9, p to 1e-8.

```python
tab = df.select(
    ps.anova_table("mpg", "wt", "cyl6", "cyl8", "hp", anova_type="II",
                   terms=[[0], [1, 2], [3]], term_names=["wt", "cyl", "hp"]).alias("a")
)["a"][0]
tab["term"], tab["f_statistic"], tab["p_value"]
```

---

## `breusch_pagan`

Breusch–Pagan test for heteroskedasticity of `lm(y ~ x)`: the squared residuals are
regressed on the same regressors, as R `lmtest::bptest(fit)`.

```python
ps.breusch_pagan(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    studentize: bool = True,     # Koenker (1981) n·R² (bptest default); False: BP (1979)
    add_intercept: bool = True,
    z: Sequence[Union[pl.Expr, str]] | None = None,   # 0.11.0: auxiliary regressors
) -> pl.Expr
```

`z` (0.11.0) gives the variance model its own regressors, as
`bptest(lm(y ~ x), varformula = ~ z)` (default: `x`). Validated against lmtest 0.9-40
for both statistics (1e-9).

**Returns:** `Struct{statistic, df, p_value}` — `statistic ~ χ²(df)` under
homoskedasticity. See [Heteroskedasticity Test Output](../outputs.md#heteroskedasticity-test-output).

---

## `white_test`

White's test: the studentized Breusch–Pagan test with the regressors, their squares and
pairwise cross-products as auxiliary regressors — R
`lmtest::bptest(fit, ~ x1 * x2 + I(x1^2) + I(x2^2))`. Duplicate auxiliary columns (e.g.
the square of a 0/1 dummy) are absorbed by the rank.

```python
ps.white_test(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    add_intercept: bool = True,
) -> pl.Expr
```

**Returns:** `Struct{statistic, df, p_value}`.

**Validation (both tests):** lmtest 0.9.40 `bptest` (studentized, non-studentized and
the White form): statistic, df and p-value to 1e-9.

```python
df.group_by("store").agg(
    ps.breusch_pagan("y", "x1", "x2").alias("bp"),
    ps.white_test("y", "x1", "x2").alias("white"),
)
```

---

## `lr_test`

Likelihood-ratio test of nested GLMs, R `anova(glm(y ~ reduced), glm(y ~ full), test =
"LRT")`: `(D_reduced − D_full)/φ` on `k_full − k_reduced` d.f. (φ = 1 for binomial /
Poisson / negative binomial, the full model's Pearson dispersion otherwise). Both models
are fitted by IRLS on the complete rows.

```python
ps.lr_test(
    y, reduced, full,
    family="binomial",      # "poisson", "gamma", "tweedie", "negative_binomial", "gaussian"
    link=None,              # binomial: logit/probit/cloglog; poisson: log/identity/sqrt
    var_power=1.5, link_power=0.0, theta=None,   # tweedie / gamma / negative_binomial
    weights=None, offset=None, add_intercept=True,
)
```

**Returns:** `{statistic, df, p_value, deviance_reduced, deviance_full, dispersion,
n_observations}`. `reduced` may be empty (intercept-only) or a list of positions in
`full`.

## `glm_score_test`

Rao score test for adding `added` to the reduced GLM, evaluated at the reduced fit only:
`statistic` / `p_value` as `anova(fit0, fit1, test = "Rao")` (scaled by the larger
model's dispersion), `z` per added column as `statmod::glm.scoretest`. Same family
options as `lr_test`.

```python
ps.glm_score_test(y, reduced=["x1"], added=["x2", "x3"], family="poisson", offset="log_expo")
```

**Returns:** `{statistic, df, p_value, z (list), n_observations}`.

## `profile_confint`

Profile-likelihood confidence intervals, R `confint(glm(...), level=)` (R >= 4.4;
`MASS::confint.glm` before). A bound the profiling grid does not reach is NaN.

```python
ps.profile_confint(y, *x, family="binomial", level=0.95, ...)
```

**Returns:** `{estimate, lower, upper, n_observations}` (lists, intercept first).

## `wald_test`

A plain function (not an expression) on any estimate and covariance:
`ps.wald_test(beta, vcov, contrast, rhs=None, df_residual=None)` tests `H0: C β = r`
with `W = (Cβ − r)ᵀ (C V Cᵀ)⁻¹ (Cβ − r)` on `q = rows(C)` d.f. (χ²), or `F = W/q` on
`(q, df_residual)` when `df_residual` is given — `car::linearHypothesis`. Returns
`{statistic, df, p_value, f_statistic, df_residual}`. Pass a `cluster_vcov` for a
cluster-robust test; GLM classes also have `.wald_test(C, rhs=, vcov=)`.

Validated against upstream `r_validation_likelihood` (glm, anova LRT / Rao,
glm.scoretest, confint) and `r_validation_anova` (linearHypothesis).

---

## See Also

- [Diagnostics](diagnostics.md) — `augment` (incl. leave-one-out / PRESS fields),
  `detect_separation`, influence and residual batteries
- [Summary & Prediction](summary-predict.md) — `se=True` on the `*_predict` expressions
