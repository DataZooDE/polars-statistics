# Penalized Models & pentrace

rms-style penalized maximum likelihood: a ridge penalty that knows the model's terms, with
separate strengths for simple, nonlinear, interaction and nonlinear-interaction columns
(`ols(penalty =)`, `lrm(penalty =)`), and `pentrace` to choose them by effective AIC. New in
0.15.0. They wrap `anofox-regression` 0.12.2 (`penalty_matrix`, `penalized_ols`, `pentrace`)
and are validated against rms 8.1.1 on the upstream fixture.

The penalty is rms's `Penalty.matrix`: each column's penalty is scaled by its variance, so
it does not depend on the units, and a categorical term is shrunk towards its average effect
rather than towards the reference level. The intercept is not penalised. The term structure
comes from the formula through [`Terms`](splines.md#terms) (splines, `cat()`, interactions
such as `rcs(x, 4) * z`).

| Column type | Penalty | Default |
|-------------|---------|---------|
| linear main effects and categorical dummies | `simple` | 0 |
| nonlinear columns of a spline or polynomial | `nonlinear` | `simple` |
| linear interaction columns | `interaction` | `nonlinear` |
| nonlinear interaction columns | `nonlinear_interaction` | `interaction` |

---

## `rms_penalized`

```text
ps.rms_penalized(formula, *, model="ols", simple=0.0, nonlinear=None, interaction=None,
                 nonlinear_interaction=None) -> pl.Expr
```

Fits a penalized OLS (`model="ols"`) or logistic (`model="logistic"`, binary response)
model per group.

| Field | Type | Meaning |
|-------|------|---------|
| `coefficients` | `List(Float64)` | intercept first, then the design columns (`Terms.column_names`) |
| `se` | `List(Float64)` | standard errors from the penalized information (rms `vcov`) |
| `se_sandwich` | `List(Float64)` | sandwich standard errors (`var.penalty = "sandwich"`, `pentrace()$var.adj`) |
| `term`, `effective_df_term` | `List` | effective degrees of freedom per term |
| `effective_df` | `Float64` | total effective d.f. (the penalized model's d.f.) |
| `lr_chi_square` | `Float64` | model likelihood-ratio χ² (unpenalized likelihood) |
| `aic` | `Float64` | `LR χ² − 2 · effective df` |
| `r_squared`, `sigma` | `Float64` | OLS only |
| `n_observations` | `UInt32` | complete cases used |

```python
f = "y ~ rcs(age, 4) * sex + cat(site, c('a', 'b', 'c'))"
df.select(ps.rms_penalized(f, model="logistic", simple=1, nonlinear=4, interaction=8))
```

---

## `pentrace`

```text
ps.pentrace(formula, simple, *, nonlinear=None, interaction=None, nonlinear_interaction=None,
            model="ols", criterion="aic_c") -> pl.Expr
```

Fits `rms_penalized` at every combination of the given values (`simple` varying fastest),
keeping only combinations in which no later component is smaller than an earlier one (rms's
`complex.more`), and picks the one that maximises `criterion`:

| `criterion` | Value |
|-------------|-------|
| `"aic_c"` (rms default) | `LR χ² − 2 df (1 + (df + 1) / (n − df − 1))` |
| `"aic"` | `LR χ² − 2 df` |
| `"bic"` | `LR χ² − df log n` |

with the effective d.f. Passing only `simple` traces one penalty for every column
(`pentrace(fit, c(0, 0.5, 1, 2))`).

**Returns** parallel lists over the grid — `simple`, `nonlinear`, `interaction`,
`nonlinear_interaction` (after the fallbacks), `df`, `lr_chi_square`, `aic`, `bic`,
`aic_c` — plus `best` (0-based row), `best_coefficients` and `n_observations`.

```python
f = "y ~ rcs(x1, 4) * x2 + cat(g, c('a', 'b', 'c'))"
t = df.select(ps.pentrace(f, [0, 2], nonlinear=[0, 4, 16], model="logistic").alias("t"))
t.select(pl.col("t").struct.field("simple", "nonlinear", "df", "aic_c")).explode(pl.all())
```

## Notes

- With every penalty 0 the fit is the ordinary OLS or logistic fit.
- Not yet available: the term-aware penalty for ordinal models (`orm(penalty.matrix =)`)
  and for other GLM families or Cox models. For those, the priors of `penalized_glm` give a
  diagonal alternative.
