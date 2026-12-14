# Ordinal & Multi-class Regression

Models for an ordered outcome — cumulative link models (`ordinal`, as `rms::orm` /
`rms::lrm` / `MASS::polr`) and the continuation-ratio model (`continuation_ratio`, as
`rms::cr.setup` + `lrm`) — and for an unordered class label: multinomial logistic regression
(`multinomial_logistic`, as scikit-learn's `LogisticRegression`). Backed by
`anofox_regression`'s `OrdinalRegressor`, `ContinuationRatioRegressor` and
`MultinomialLogisticRegressor`.

All expressions work with `group_by` and `.over()`. Rows with a null / non-finite value in any
used column are dropped before fitting; a fit that fails on the data (e.g. a single outcome
level) returns the all-NaN struct, while an invalid option raises.

---

## Outcome Encoding

The outcome `y` may be:

| dtype | Levels | `levels` reported | `labels` reported |
|-------|--------|-------------------|-------------------|
| numeric / boolean | sorted distinct values | the values | the values (`"1"`, `"2.5"`) |
| `pl.String` | lexicographic order | codes `0..k-1` | the strings |
| `pl.Enum` | the Enum's category order | codes `0..k-1` (category positions) | the categories |

Use a `pl.Enum` to give string levels a meaningful order
(`pl.col("grade").cast(pl.Enum(["low", "medium", "high"]))`). A plain `pl.Categorical` is
ordered by its physical codes, which follow first appearance — cast it to `pl.Enum` first.
Predicted means and quantiles are on the scale of `levels` (so codes for String / Enum
outcomes). The [classes](../classes/ordinal.md) take numeric arrays or string labels, with an
optional `levels=` order.

---

## Cumulative Link Models

For ordered levels `y_1 < … < y_k`:

```text
P(Y >= y_{j+1} | x) = F(alpha_j + x'beta),   j = 1, …, k - 1
```

with decreasing intercepts `alpha_j` and the link `F` (`"logistic"` — proportional odds —
`"probit"`, `"loglog"`, `"cloglog"`, `"cauchit"`, named as `orm`'s `family`). A continuous
outcome (one intercept per distinct value) gives `orm`'s semiparametric regression; the fit is
Newton–Raphson with a tridiagonal intercept block, so this stays cheap.

!!! note "Sign convention"
    `intercepts` and `coefficients` follow `rms::orm` / `lrm`: a **positive coefficient shifts
    the distribution towards higher levels**. `MASS::polr` writes
    `P(Y <= y_j | x) = F(zeta_j - x'beta)` — the same `coefficients` and thresholds
    `zeta_j = -alpha_j`, reported as `thresholds`. (`ordinal::clm` uses polr's convention.)

Shared arguments:

| Argument | Meaning |
|----------|---------|
| `y` | Ordered outcome (see [Outcome Encoding](#outcome-encoding)) |
| `*x` | Predictors (none for an intercept-only model); no intercept column |
| `weights` | Case weights |
| `offset` | Offset added to the linear predictor (not applied to predictions) |
| `cluster` | Cluster labels → `rms::robcov` standard errors (`ordinal` / `ordinal_summary`) |
| `link` | `"logistic"` (default), `"probit"`, `"loglog"`, `"cloglog"`, `"cauchit"` |
| `penalty` | Ridge penalty `penalty/2 * sum(beta**2)` on the slopes (`orm(penalty=)`) |
| `max_iter`, `tol` | Newton iterations (100) and score tolerance (`1e-10`) |

### `ordinal`

```text
ps.ordinal(y, *x, weights=None, offset=None, cluster=None, link="logistic", penalty=0.0,
           max_iter=100, tol=1e-10) -> pl.Expr
```

**Returns:** a struct with `labels`, `levels`, `counts`, `intercepts`, `thresholds`
(`-intercepts`), `intercept_std_errors`, `coefficients`, `std_errors`, `z_values`,
`p_values`, `robust_std_errors`, `log_likelihood`, `null_log_likelihood`, `lr_chisq`,
`lr_df` (effective d.f. of the slopes), `lr_p_value`, `aic`, `n_observations`,
`iterations`, `converged`. With `cluster`, `robust_std_errors` holds the cluster-robust
standard errors of `(intercepts, coefficients)` and the reported standard errors, z and
p-values use them. See [Ordinal Output](../outputs.md#ordinal-output).

!!! note "Many distinct values"
    The intercept and cluster-robust standard errors and the quantile limits need the dense
    `(k - 1 + p)²` covariance. Above 5000 intercepts (a continuous outcome with many
    distinct values) they are NaN, while the slopes' standard errors stay exact (they cost
    `O(k p²)`); the `Ordinal` class's `vcov` raises there (use `vcov_slopes`).

```python
import polars as pl
import polars_statistics as ps

df = df.with_columns(pl.col("grade").cast(pl.Enum(["low", "medium", "high"])))
df.group_by("site").agg(ps.ordinal("grade", "age", "dose").alias("fit"))
```

### `ordinal_summary`

```text
ps.ordinal_summary(y, *x, weights=None, offset=None, cluster=None, link="logistic",
                   penalty=0.0, conf_level=0.95, max_iter=100, tol=1e-10) -> pl.Expr
```

The 7-field tidy table: one row per intercept (`y>=<label>`, the `orm` intercept of
`P(Y >= label)`), then one per slope (`x1..xp`), with Wald z inference and normal intervals.

### `ordinal_predict`

```text
ps.ordinal_predict(y, *x, type="mean", q=0.5, quantile_method="interpolated", weights=None,
                   offset=None, link="logistic", penalty=0.0, conf_level=0.95, max_iter=100,
                   tol=1e-10, name=None) -> pl.Expr
```

| `type` | `{name}_prediction` | `{name}_lower` / `{name}_upper` |
|--------|---------------------|---------------------------------|
| `"mean"` | `sum_j y_j P(Y = y_j \| x)` (`rms::Mean.orm`) | delta-method normal limits |
| `"lp"` | `x'beta` | `NaN` |
| `"quantile"` | `q`-quantile (`rms::Quantile.orm`; `"interpolated"` or `"discrete"`) | pointwise limits (`Quantile.orm(conf.int=)`) |

Rows with a null outcome but finite predictors are predicted too, so new rows can be scored by
appending them. Default prefix `ordinal_predict`.

### `ordinal_predict_proba`

```text
ps.ordinal_predict_proba(y, *x, weights=None, offset=None, link="logistic", penalty=0.0,
                         max_iter=100, tol=1e-10, name=None) -> pl.Expr
```

Per row: `{name}_class` (label of the most probable level) and `{name}_probabilities`
(`List[Float64]`, `P(Y = y_j | x)` in level order). Default prefix `ordinal_proba`. See
[Class Prediction Output](../outputs.md#class-prediction-output).

### `ordinal_po_test`

```text
ps.ordinal_po_test(y, *x, columns=None, weights=None, offset=None, link="logistic",
                   max_iter=100, tol=1e-10) -> pl.Expr
```

Score test of proportional odds (parallel slopes, RMS §13.3) for the 0-based predictor
positions `columns` (all when `None`): the alternative gives each tested predictor its own
slope at every cut-point. **Returns** `statistic`, `df` (`len(columns) * (k - 2)`),
`p_value`. Dense in the number of levels — meant for a modest number of categories. The
graphical check `plot.xmean.ordinaly` is
[`Ordinal.xmean_ordinaly`](../classes/ordinal.md#ordinal).

```python
df.select(ps.ordinal_po_test("grade", "age", "dose", columns=[1]).alias("po"))
```

---

## Continuation-Ratio Model

```text
logit P(Y = y_j | Y >= y_j, x) = theta_j + x'gamma  (+ x'gamma_j for cohort-specific terms)
```

for `j = 1, …, k - 1` (RMS §13.4): each row becomes one binary record per cohort it reaches,
and a logistic regression with cohort indicators is fitted on the expanded data
(`rms::cr.setup` + `lrm`). Needs at least three outcome levels.

Coefficients, in order (`terms`): `Intercept` (`theta_1`), the cohort effects
`cohort=y>=<label>` (`theta_j - theta_1`; the first cohort — rms's `"all"` — is the
reference), the slopes `x1..xp`, then for each `cohort_specific` predictor
`x<j>:cohort=y>=<label>` (cohort fastest).

### `continuation_ratio`

```text
ps.continuation_ratio(y, *x, weights=None, cohort_specific=None) -> pl.Expr
```

`cohort_specific` lists 0-based predictor positions whose slope may differ by cohort.
**Returns** `labels`, `terms`, `levels`, `coefficients`, `std_errors`, `z_values`,
`p_values`, `log_likelihood`, `aic`, `n_observations`, `iterations`, `converged`. See
[Continuation-Ratio Output](../outputs.md#continuation-ratio-output).

### `continuation_ratio_summary`

```text
ps.continuation_ratio_summary(y, *x, weights=None, cohort_specific=None,
                              conf_level=0.95) -> pl.Expr
```

The 7-field tidy table, one row per coefficient in `terms` order (Wald z, as `lrm`).

### `continuation_ratio_predict`

```text
ps.continuation_ratio_predict(y, *x, type="prob", weights=None, cohort_specific=None,
                              name=None) -> pl.Expr
```

Per row: `{name}_class` and `{name}_probabilities` — `P(Y = y_j | x)` for every level
(`type="prob"`) or the conditional `P(Y = y_j | Y >= y_j, x)` for the first `k - 1` levels
(`type="conditional"`). Default prefix `continuation_ratio_predict`.

---

## Multinomial Logistic Regression

Softmax regression with sklearn's elastic-net objective
`sum_i w_i loss_i + (1/C) (l1_ratio ||B||_1 + (1 - l1_ratio)/2 ||B||_2^2)` and unpenalized
intercepts. `C=float("inf")` is the unpenalized maximum-likelihood fit of
`nnet::multinom`. With two classes there is one linear predictor (the log-odds of the second
class); with `K >= 3` one per class, centred to sum to zero across classes (the softmax
coefficients are only identified up to that shift). No standard errors are reported.

### `multinomial_logistic`

```text
ps.multinomial_logistic(y, *x, weights=None, C=1.0, l1_ratio=0.0, with_intercept=True,
                        max_iter=100, tol=1e-8) -> pl.Expr
```

**Returns** `classes` (labels), `class_values`, `coefficients` (`List[List[Float64]]`, one
inner list per linear predictor), `intercepts`, `log_likelihood`, `objective`, `accuracy`
(training), `n_observations`, `iterations`, `converged`. See
[Multinomial Logistic Output](../outputs.md#multinomial-logistic-output).

### `multinomial_logistic_predict`

```text
ps.multinomial_logistic_predict(y, *x, weights=None, C=1.0, l1_ratio=0.0,
                                with_intercept=True, max_iter=100, tol=1e-8,
                                name=None) -> pl.Expr
```

Per row: `{name}_class` (predicted label) and `{name}_probabilities` (in `classes` order).
Default prefix `multinomial_predict`.

```python
df.with_columns(
    ps.multinomial_logistic_predict("species", "x1", "x2", C=float("inf")).alias("p")
).unnest("p")
```

---

## Validated against R

- `ordinal` / `Ordinal` against `rms::orm` (all five links on a continuous outcome and five
  categories; weights; offsets): intercepts and coefficients (`1e-5`–`1e-6`), log-likelihoods
  (`1e-9`), the full covariance (`1e-6`), `Mean.orm` with its standard error and
  `Quantile.orm` (`1e-5`), the quantile limits of `Quantile.orm(conf.int=)` (`1e-5`),
  `MASS::polr`'s `zeta` and `coefficients` (`1e-5`), `rms::robcov` and `orm`'s LR test
  (`1e-8`), the proportional-odds score test (`numDeriv`, `1e-6`) and
  `plot.xmean.ordinaly` (`1e-7`) — upstream `anofox-regression` 0.12.2 fixtures.
- `continuation_ratio` against `rms::cr.setup` + `lrm` and `glm` (equal and cohort-specific
  slopes, case weights): coefficients (`1e-7`), covariance (`1e-6`), log-likelihood
  (`1e-9`) and conditional probabilities (`1e-7`).
- `multinomial_logistic` (unpenalized) against `nnet::multinom` on `MASS::housing`
  (3 classes unweighted and with `Freq` weights; 2 classes): class probabilities (`1e-6`) and
  log-likelihood (`1e-8`); generator `tests/fixtures/multinomial_v012_reference.R`.

---

## See Also

- [Ordinal & Multi-class Classes](../classes/ordinal.md) - `Ordinal`, `ContinuationRatio`, `MultinomialLogistic`
- [GLM](glm.md) - binary logistic regression
- [Output Structures](../outputs.md) - Full struct field definitions
