# Regression Splines & Model Terms

Regression-spline bases are the foundation of the rms modelling style (Harrell, *Regression
Modeling Strategies*, §2.4). You let a continuous predictor bend with a restricted cubic
spline instead of assuming linearity, and you test the nonlinear part as one chunk. Backed
by `anofox_regression::splines` and validated against `Hmisc::rcspline.eval`,
`Hmisc::rcspline.restate`, `rms::rcs`, `rms::lsp` and scikit-learn's `SplineTransformer`.

There are three ways to use a spline:

| Use | Example |
|-----|---------|
| Basis expression | `df.select(ps.rcs("age", 4).struct.unnest())` |
| Formula term (every `*_formula` builder) | `ps.ols_formula("y ~ rcs(age, 4) + sex")` |
| Term structure for term-level inference | `t = ps.terms("y ~ rcs(age, 4) + sex")` |

Knots placed from the data are computed **per group** inside `group_by` / `over`, the same
way `poly()` centres per group. To evaluate a fitted spline on new data, pass the training
knots explicitly (`knots=`). `ps.rcs_knots` and `ps.bspline_knots` report them.

---

## `rcs`

```text
ps.rcs(x, n_knots=5, *, knots=None, norm=2, fractied=0.05) -> pl.Expr
```

This is the restricted (natural) cubic spline basis of `rms::rcs` /
`Hmisc::rcspline.eval(inclx=TRUE)`. With `k` knots there are `k − 1` columns: `x` itself and
`k − 2` nonlinear terms, and the function is linear beyond the outer knots.

| Parameter | Meaning |
|-----------|---------|
| `n_knots` | Number of default knots. They sit at the quantiles of RMS Table 2.3: outer quantiles 0.10 for 3 knots, 0.05 for 4–6 and 0.025 for 7 or more. Below 100 values, the outer knots move to the 5th smallest and largest value. |
| `knots` | Explicit knots (sorted and de-duplicated; at least 3) |
| `norm` | `0` no normalisation, `1` by the cube of the last interval, `2` by `(t_k − t_1)²` (rms default; terms on the scale of `x`) |
| `fractied` | Tied-extreme fraction of `rcspline.eval` |

**Returns:** a struct with fields `x`, `x'`, `x''`, … (the input name primed, as rms names
them). There is one row per input row. Null input rows give null fields, and non-finite
values are ignored when placing knots.

The struct width is fixed by `n_knots`. When the data have too few distinct values for that
many default knots, R silently returns fewer; `rcs` raises instead and names the count that
works. `rcs_knots` shows the knots R would place.

```python
import polars_statistics as ps

df.select(ps.rcs("age", 4).struct.unnest())                     # age, age', age''
df.group_by("site").agg(ps.rcs_knots("age", 4).alias("knots"))  # knots per site
new.select(ps.rcs("age", knots=[34.0, 47.0, 58.0, 71.0]).struct.unnest())
```

## `rcs_knots`

```text
ps.rcs_knots(x, n_knots=5, *, norm=2, fractied=0.05) -> pl.Expr
```

The default knots, as `Hmisc::rcspline.eval(x, nk, knots.only=TRUE)`. Returns a
`List(Float64)`, one value per group (an aggregation).

## `rcs_restate`

```text
ps.rcs_restate(knots, coefficients, intercept=0.0, norm=2) -> dict
```

Restates a fitted `rcs` term in truncated-power form, as `Hmisc::rcspline.restate`:
`f(x) = intercept + linear·x + Σ_j cubic[j]·(x − t_j)₊³`. It returns `intercept`, `linear`,
`knots` and `cubic`, with one cubic coefficient per knot.

## `lsp`

```text
ps.lsp(x, knots) -> pl.Expr
```

This is the linear-spline basis of `rms::lsp`: `x` and the hinge terms `(x − t_j)₊`, with
fields `x`, `x'`, …. The hinges are the nonlinear part, as in rms.

## `bspline`

```text
ps.bspline(x, n_knots=5, degree=3, *, knots=None, knot_placement="uniform",
           extrapolation="constant", include_bias=True) -> pl.Expr
```

This is the B-spline basis of scikit-learn's `SplineTransformer` for one feature (not R's
`splines::bs`, whose knot conventions differ). It has `n_knots + degree − 1` columns
(`n_knots − 1` with `extrapolation="periodic"`), and one fewer with `include_bias=False`.
The fields are named `x_sp_0`, `x_sp_1`, ….

| Parameter | Meaning |
|-----------|---------|
| `knot_placement` | `"uniform"` (min to max) or `"quantile"` |
| `extrapolation` | `"constant"`, `"linear"`, `"continue"`, `"periodic"` or `"error"` |
| `include_bias` | Keep the last spline. The full basis sums to one, so drop it next to an intercept. |

## `bspline_knots`

```text
ps.bspline_knots(x, n_knots=5, *, knot_placement="uniform") -> pl.Expr
```

The base knots `bspline` places on the data (`List(Float64)`, one value per group).

---

## Formula terms

Every `*_formula` builder accepts spline terms. See [Formula Syntax](formula.md).

| Term | Same as |
|------|---------|
| `rcs(x, 4)` | `ps.rcs(x, 4)` |
| `rcs(x, c(20, 40, 60))` or `rcs(x, [20, 40, 60])` | `ps.rcs(x, knots=[...])` |
| `rcs(x, nk=5, norm=0)` | keyword arguments `n_knots` (alias `nk`), `knots`, `norm`, `fractied` |
| `lsp(x, c(1, 2))` | `ps.lsp(x, [1, 2])` |
| `bs(x, 5)` / `bs(x, 5, 2)` | `ps.bspline(x, n_knots=5, degree=2, include_bias=False)` |
| `bs(x, knots=c(0, 1, 2), extrapolation='linear')` | keyword arguments `n_knots`, `degree`, `knots`, `knot_placement`, `extrapolation`, `include_bias` |

`bs()` drops the bias column by default because formula models have an intercept.

### Interactions and categorical terms

| Term | Columns |
|------|---------|
| `rcs(x, 4) * z` | `rcs(x, 4)`, `z` and their interaction `rcs(x, 4):z` |
| `rcs(x, 4):z` | the interaction only: `x:z`, `x':z`, `x'':z` |
| `rcs(x, 4) * rcs(z, 3)` | both main effects and the full tensor product (6 columns) |
| `rcs(x, 4) %ia% rcs(z, 3)` | rms's restricted interaction, without the doubly nonlinear products (`x':z'`, ...) |
| `cat(g, c(1, 2, 3))`, `cat(g, c("a", "b"))` | one 0 / 1 indicator per level after the first (the reference), named `g=2`, `g=3` |
| `cat(g, c("a", "b")) * x` | the indicators, `x` and their products `g=b:x` |

- An interaction with a spline, `cat()` or `poly()` term has exactly two factors. Plain
  variables still combine freely (`a:b:c`, `a * b * c`).
- The columns of an interaction are ordered as in anofox-regression's `TermMap`: the full
  product with the first factor varying fastest; `%ia%` with the second factor varying
  fastest.
- `cat()` needs its levels, because the number of design columns must be known before the
  data is seen. A null value gives null indicators (the row is dropped by the fit).
- A term that appears twice (`rcs(x, 4) * z + rcs(x, 4) * w`) is kept once, as in R.

```python
df.group_by("site").agg(
    ps.ols_formula("sbp ~ rcs(age, 4) + sex + lsp(bmi, c(25, 30))").alias("model")
)
df.select(ps.logistic_formula("event ~ rcs(age, 5) + treat").alias("model"))
```

---

## `Terms`

```text
ps.Terms.from_formula(formula) -> Terms        # also ps.terms(formula)
```

`Terms` is the term structure of a formula: which design columns belong to which term, and
which of them are nonlinear. `rcs(age, 4)` is **one** term with three columns, two of them
nonlinear. Term-level inference (Wald chunk tests, `fastbw`, effects, nomograms,
`pentrace`) works on this grouping. One-sided formulas (`"~ rcs(age, 4) + sex"`) are
allowed.

| Member | Meaning |
|--------|---------|
| `response`, `names`, `column_names`, `n_columns`, `nonlinear` | Structure; positions are 0-based and exclude the intercept |
| `exprs` | One expression per design column (aliased to `column_names`), the same ones every `*_formula` builder fits |
| `t["age"]` | A `TermInfo` with `name`, `kind` (`linear`, `rcs`, `lsp`, `bs`, `poly`, `transform`, `categorical`, `interaction`), `variables`, `columns`, `column_names`, `nonlinear`, `nonlinear_columns`, `options` (spline options or categorical `levels`), `interaction_of` (parent term names), `restricted` (`%ia%`) |
| `anova_kwargs()` | `{"terms": [[0, 1, 2], [3]], "term_names": ["age", "sex"]}` for `ps.anova_table` |
| `with_knots(df)` | The same terms with data-driven spline knots placed on `df` and frozen, for new rows or one set of knots across groups (see [Effects](rms-effects.md#frozen-knots-termswith_knots)) |
| `rms_kwargs()` | The term structure for [`wald_anova` and `fastbw`](rms-anova.md); raises if an interaction's main effects are missing, it has more than two factors, or a plain `x:z` multiplies a spline's raw column |
| `design(df)` | `df.select(t.exprs)` |
| `to_dicts()` | Plain-data form (`name`, `kind`, `variables`, `columns`, `column_names`, `nonlinear`, `interaction_of`) |

```python
t = ps.terms("sbp ~ rcs(age, 4) + sex")
t["age"].columns, t["age"].nonlinear_columns     # (0, 1, 2), (1, 2)

# per-term (3 df for age) instead of per-column sums of squares
df.select(ps.anova_table(t.response, *t.exprs, **t.anova_kwargs()).alias("anova"))
```

Two different terms with the same name (`x + rcs(x, 4)`) raise.
