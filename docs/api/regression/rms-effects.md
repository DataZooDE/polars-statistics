# Effects, Contrasts, Predict & Nomogram

rms-style interpretation of a fitted model on its own scale: inter-quartile-range effects
(`summary.rms`), contrasts between settings (`contrast.rms`), partial-effect curves
(`Predict`) and nomograms (`nomogram`). New in 0.15.0. They wrap `anofox-regression` 0.12.2 (`effects::ModelSpec`) and
are validated against rms 8.1.1 `datadist`, `summary`, `contrast`, `Predict` and
`nomogram` on the upstream fixtures.

Each expression fits an OLS or logistic model per group with the formula's terms, so it
works in `select`, `group_by().agg()` and `over()`. The **predictors** are the formula's main
effects:

| Term | Predictor |
|------|-----------|
| `x` | linear |
| `rcs(x, 4)`, `rcs(x, c(...))` | restricted cubic spline (knots placed on the group's data, or frozen) |
| `lsp(x, c(...))` | linear spline |
| `cat(g, c(...))` | categorical (treatment contrasts, first level the reference) |

plus two-way interactions of them, including rms `%ia%`. `poly()`, `bs()` and `I()` terms are
not supported here.

**`datadist` limits** come from each group's data: the effect of a numeric predictor runs
from its lower to its upper quartile; predictors that are not varied are held at their
median (numeric) or most frequent level (categorical); `Predict` curves span the `10/n` and
`1 − 10/n` quantiles (`n ≥ 200`, as rms).

Intervals use the t distribution on the residual degrees of freedom for OLS and the normal
distribution for logistic models. Logistic effects are on the log-odds scale.

---

## `rms_summary`

```text
ps.rms_summary(formula, *, model="ols", level=0.95) -> pl.Expr
```

One row per numeric predictor (its inter-quartile effect) and per non-reference level of a
categorical predictor (its effect against the adjust-to level), the other predictors at
their adjust-to values. With an interaction, a predictor's effect is evaluated at the other
predictor's adjust-to value, as in rms.

| Field | Type | Meaning |
|-------|------|---------|
| `predictor` | `List(String)` | predictor name |
| `low`, `high`, `diff` | `List(Float64)` | the two settings and their difference (null for categorical rows) |
| `low_level`, `high_level` | `List(String)` | the compared levels of a categorical row (`low_level` is the adjust-to level) |
| `effect`, `se`, `lower`, `upper` | `List(Float64)` | effect on the linear predictor, its standard error and confidence limits |
| `ratio`, `ratio_lower`, `ratio_upper` | `List(Float64)` | logistic models: odds ratio and limits (`exp`); null for OLS |
| `n_observations` | `UInt32` | complete cases used |

```python
f = "y ~ rcs(age, 4) * sex + cat(grade, c(1, 2, 3))"
s = df.select(ps.rms_summary(f, model="logistic").alias("s"))
s.select(pl.col("s").struct.field("predictor", "effect", "ratio", "ratio_lower",
                                  "ratio_upper")).explode(pl.all())
```

---

## `rms_contrast`

```text
ps.rms_contrast(formula, a, b, *, a2=None, b2=None, model="ols", level=0.95) -> pl.Expr
```

The difference of the linear predictor between setting `a` and setting `b`, each a dict
`{predictor: value}` (levels for categorical predictors); unnamed predictors stay at their
adjust-to values. With `a2` and `b2`, the double difference `(a − b) − (a2 − b2)`: how an
effect changes across an interacting predictor.

Returns a struct `estimate`, `se`, `lower`, `upper`, `statistic` (t or z), `p_value`,
`n_observations`.

```python
f = "y ~ rcs(age, 4) * bmi + cat(site, c('a', 'b', 'c'))"
df.select(ps.rms_contrast(f, {"age": 60}, {"age": 45}))              # age 60 vs 45
df.select(ps.rms_contrast(f, {"site": "c"}, {"site": "a"}))           # site c vs a
df.select(ps.rms_contrast(f, {"age": 60, "bmi": 30}, {"age": 45, "bmi": 30},
                          a2={"age": 60, "bmi": 22}, b2={"age": 45, "bmi": 22}))
```

---

## `rms_predict`

```text
ps.rms_predict(formula, predictor, *, values=None, model="ols", level=0.95,
               simultaneous=False) -> pl.Expr
```

The linear predictor with its standard error and confidence band as `predictor` varies, the
other predictors at their adjust-to values. By default 200 points over the `datadist`
prediction range, or every level of a categorical predictor. `simultaneous=True` gives a
band that covers the whole curve at `level` (`conf.type = "simultaneous"`, multivariate t or
normal critical value) instead of pointwise intervals.

Returns parallel lists `value`, `level` (the level of a categorical predictor, null
otherwise), `estimate`, `se`, `lower`, `upper`, and scalars `critical` and `n_observations`.

```python
p = df.select(ps.rms_predict("y ~ rcs(age, 4) + sex", "age").alias("p"))
p.select(pl.col("p").struct.field("value", "estimate", "lower", "upper")).explode(pl.all())
```

---

## `rms_nomogram`

```text
ps.rms_nomogram(formula, *, model="logistic", fun=None, values=None, maxscale=100.0,
                nint=10) -> pl.Expr
```

A nomogram of a **main-effects** model, as `rms::nomogram`. Every predictor's contribution
to the linear predictor becomes an axis of points, 0 at its least favourable value; the
widest axis spans `maxscale` points. A patient's total points map to the linear predictor
and, with `fun`, to a probability (`"plogis"`) or an exp scale (`"exp"`, e.g. odds).

Default ticks are a categorical predictor's levels, a numeric predictor's distinct values
when at most 10, or `pretty(range, nint)`; `values={"age": [30, 50, 70]}` overrides them.

| Field | Type | Meaning |
|-------|------|---------|
| `axis`, `value`, `level`, `xbeta`, `points` | lists | the predictor axes in long form: one entry per tick (`level` is the categorical label; `xbeta` the predictor's term of the linear predictor) |
| `scale` | `Float64` | points per unit of the linear predictor |
| `intercept` | `Float64` | linear predictor at 0 total points |
| `total_points` | `List(Float64)` | ticks of the total-points axis |
| `lp_at`, `lp_points` | `List(Float64)` | linear-predictor axis: values and their positions in points |
| `fun_at`, `fun_points` | `List(Float64)` | function axis (empty without `fun`) |
| `n_observations` | `UInt32` | complete cases used |

```python
f = "y ~ rcs(age, 4) + cat(sex, c(0, 1)) + chol + grade"
nom = df.select(ps.rms_nomogram(f, fun="plogis").alias("n"))["n"][0]
axes = pl.DataFrame({k: nom[k] for k in ("axis", "value", "level", "points")})
risk = pl.DataFrame({"risk": nom["fun_at"], "points": nom["fun_points"]})
```

### `rms_nomogram_from_fit`

```text
ps.rms_nomogram_from_fit(beta, terms, data, *, linear_predictors=None, fun=None,
                         values=None, maxscale=100.0, nint=10) -> dict
```

The same nomogram from a fit made elsewhere: `beta` intercept first (0 for a model without
one, such as Cox), then the slopes in the design order of `terms`; `data` is the fitting
data (knots and default ticks come from it). `linear_predictors` defaults to `b0 + X b` on
`data`. Returns `axes` (a `pl.DataFrame`) and the scalar and axis fields above.

---

## Frozen knots: `Terms.with_knots`

rms places spline knots once, on the training data. The expressions above place them on each
group's data. To use one set of knots everywhere — every group, or new rows — freeze them
first:

```python
t = ps.terms("y ~ rcs(age, 4) + sex").with_knots(train)
t["age"].options["knots"]          # the knots placed on train
df.group_by("site").agg(ps.rms_summary(t))
t.design(new_rows)                 # the training basis on new data
```

## Notes

- A categorical value that is not one of the `cat()` levels is treated as missing (the row
  is dropped).
- A nomogram needs a main-effects model: interactions raise.
- Not yet available: summary, contrast and `Predict` from a fit's coefficients (e.g. hazard
  ratios of a Cox model), and `Predict` on the response scale (`fun=`).
