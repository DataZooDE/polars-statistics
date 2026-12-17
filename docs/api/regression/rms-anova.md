# Term Tests: Wald ANOVA & fastbw

rms-style inference on **terms**, not columns: a `rcs(age, 4)` term is tested, or deleted,
as one chunk of its three columns. New in 0.15.0. They wrap `anofox-regression` 0.12.2
(`inference::anova`, `inference::fastbw`) and are validated against rms 8.1.1 `anova` and
`fastbw` on the upstream fixtures.

The term structure comes from the formula through [`Terms`](splines.md#terms), so spline
terms, their interactions (`rcs(x, 4) * z`, `rcs(x, 4) %ia% rcs(z, 3)`) and categorical
terms (`cat(g, c(1, 2, 3))`) are grouped the way rms groups them.

Each function has two forms:

| Form | Fits | Use it for |
|------|------|------------|
| `wald_anova(formula)`, `fastbw(formula)` | OLS or logistic per group, with an intercept, on the complete cases | `select`, `group_by().agg()`, `over()` |
| `wald_anova_from_fit(beta, vcov, terms)`, `fastbw_from_fit(beta, vcov, terms)` | nothing; takes any fit's coefficients and covariance | robust, cluster or bootstrap covariances; ordinal or other models |

---

## `wald_anova`

```text
ps.wald_anova(formula, *, model="ols", test="F") -> pl.Expr
```

Wald chunk tests per term, as `rms::anova`. For every term the table has:

- one row testing all its columns, together with every interaction it takes part in
  (`x1  (Factor+Higher Order Factors)`), followed by ` All Interactions`;
- a ` Nonlinear` row over its nonlinear columns (spline and polynomial terms);
- for each interaction, its own test and its nonlinear parts
  (` Nonlinear Interaction : f(A,B) vs. AB`, ...);
- the totals: `TOTAL NONLINEAR`, `TOTAL INTERACTION`, `TOTAL NONLINEAR + INTERACTION`,
  `TOTAL` (each only when rms prints it).

| Parameter | Meaning |
|-----------|---------|
| `formula` | Model formula with a response, or a `Terms`. Interactions must be two-way, and their main effects must be in the model. |
| `model` | `"ols"` (`rms::ols`) or `"logistic"` (`rms::lrm`, 0 / 1 response) |
| `test` | OLS: `"F"` (F tests on the residual d.f., the rms default) or `"Chisq"`. Logistic fits always use χ². |

**Returns** a struct with parallel lists, one entry per row:

| Field | Type | Meaning |
|-------|------|---------|
| `label` | `List(String)` | rms row label |
| `kind` | `List(String)` | `main_effect`, `combined_effect`, `interaction`, `combined_interactions`, `nonlinear`, `nonlinear_interaction`, `doubly_nonlinear_interaction`, `nonlinear_interaction_first`, `nonlinear_interaction_second`, `total_nonlinear`, `total_interaction`, `total_nonlinear_interaction`, `total` |
| `term` | `List(String)` | formula term of the row (null for totals) |
| `df` | `List(UInt32)` | degrees of freedom |
| `chi_square` | `List(Float64)` | Wald χ² |
| `f_statistic` | `List(Float64)` | `χ² / df` (null for χ² tests) |
| `p_value` | `List(Float64)` | from F or χ² |
| `partial_ss` | `List(Float64)` | partial sums of squares (OLS; null otherwise) |
| `df_residual` | `Float64` | residual d.f. of the F tests |
| `error_ss`, `error_ms` | `Float64` | residual sum and mean square (OLS) |
| `n_observations` | `UInt32` | complete cases used |

A failed fit gives empty lists.

```python
import polars as pl
import polars_statistics as ps

a = df.select(ps.wald_anova("y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4").alias("a"))
a.select(pl.col("a").struct.field("label", "df", "f_statistic", "p_value")).explode(pl.all())

# one table per site, logistic model
df.group_by("site").agg(
    ps.wald_anova("event ~ rcs(age, 4) + sex + cat(grade, c(1, 2, 3))", model="logistic")
)
```

---

## `wald_anova_from_fit`

```text
ps.wald_anova_from_fit(beta, vcov, terms, *, n_intercepts=1, df_residual=None,
                       sigma2=None) -> pl.DataFrame
```

The same table from any coefficients and covariance: a model's robust or cluster-robust
covariance, a bootstrap covariance, or a fit made elsewhere. `beta` holds `n_intercepts`
intercepts first (ignored), then the slopes in the design order of `terms`
(`Terms.column_names`). `df_residual` switches to F tests; `sigma2` adds `partial_ss` and an
`ERROR` row (`anova.rms(ss = TRUE)`). Needs no numpy: lists work.

```python
t = ps.terms("y ~ rcs(age, 4) * sex + chol")
m = ps.OLS().fit(t.design(df).to_numpy(), df["y"].to_numpy())
ps.wald_anova_from_fit([m.intercept, *m.coefficients], m.vcov(), t)
```

---

## `fastbw`

```text
ps.fastbw(formula, *, model="ols", rule="aic", type="residual", sls=0.05, aics=0.0,
          k_aic=2.0) -> pl.Expr
```

Fast backward step-down, as `rms::fastbw`: deletes whole terms, one at a time, using the
Wald statistics of the full fit (no refits), until the next deletion would break `rule`.
The term hierarchy is ignored, as in rms (an interaction's main effect can be deleted).

| Parameter | Meaning |
|-----------|---------|
| `rule` | `"aic"`: delete while `χ² − k_aic·df < aics`; `"p"`: delete while `p > sls` |
| `type` | `"residual"` tests the chunk of all deleted terms (rms default); `"individual"` each term alone |
| `sls`, `aics`, `k_aic` | thresholds; `k_aic=log(n)` gives a BIC-like rule |

**Returns** a struct: parallel lists over the deleted terms in deletion order (`deleted`,
`chi_square`, `df`, `p_value`, `residual_chi_square`, `residual_df`, `residual_p_value`,
`aic`), `kept` (term names, formula order), `coefficients` (intercept first, design order,
0 for deleted columns: rms's approximate reduced model) and `n_observations`.

```python
f = "y ~ rcs(x1, 4) + x2 + x3 + cat(g, c(1, 2, 3))"
bw = df.select(ps.fastbw(f, model="logistic", rule="p", sls=0.1).alias("bw"))["bw"][0]
bw["deleted"], bw["kept"]
```

## `fastbw_from_fit`

```text
ps.fastbw_from_fit(beta, vcov, terms, *, n_intercepts=1, rule="aic", type="residual",
                   sls=0.05, aics=0.0, k_aic=2.0) -> dict
```

Returns `deleted` (a `pl.DataFrame` with the step statistics), `kept`, and `coefficients` /
`vcov` of the reduced model in the input layout (zeros for deleted columns). Use
`n_intercepts = k - 1` for an ordinal model with `k` levels.

---

## Notes

- Fits use the complete cases of the response and every design column.
- Interactions must be two-way, and both main effects must be in the formula (rms tests an
  interaction together with its main effects). A plain `x:z` next to `rcs(x, 4)` multiplies
  the raw `x` only; write `rcs(x, 4):z` instead.
- A `bs()` term has no separate linear column, so it gets no ` Nonlinear` row and does not
  count towards `TOTAL NONLINEAR`.
- Not yet available: `fastbw(force=)` and the refit after deletion (refit with the `kept`
  terms instead).
