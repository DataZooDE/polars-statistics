# Generalized Linear Models (GLM)

GLM models for binary classification, count data, and other non-normal response distributions.

## Penalized IRLS

All GLM expressions (`logistic`, `poisson`, `negative_binomial`, `tweedie`, `probit`, `cloglog`) accept a `lambda_` kwarg (default `0.0`) that adds an L2 (ridge) penalty on the coefficients inside the IRLS update. Set `lambda_ > 0` to stabilize estimation under collinearity or quasi-separation.

The sklearn-style `logistic_regression` exposes the same penalty via `C = 1 / lambda_` and an explicit `penalty` choice.

---

## `logistic`

Logistic regression for binary classification.

```python
ps.logistic(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output)

**Example:**
```python
df.group_by("group").agg(ps.logistic("success", "x1", "x2").alias("model"))
```

---

## `logistic_regression`

Sklearn-style logistic regression. Distinct from [`logistic`](#logistic): uses inverse-strength regularization `C = 1 / lambda_` and an explicit `penalty` choice. Returns the same [GLM Output](../outputs.md#glm-output) schema.

```python
ps.logistic_regression(
    y: Union[pl.Expr, str],      # Binary (0/1)
    *x: Union[pl.Expr, str],
    penalty: str = "l2",          # "l2" or "none"
    C: float = 1.0,               # Inverse of regularization strength
    threshold: float = 0.5,
    max_iter: int = 100,
    tol: float = 1e-8,
    with_intercept: bool = True,
    compute_inference: bool = False,   # 0.11.0
    confidence_level: float = 0.95,    # 0.11.0
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output), plus (0.11.0) trailing Wald
inference fields `std_errors`, `z_values`, `p_values`, `conf_interval_lower`,
`conf_interval_upper` (lists over the slopes) and `intercept_std_error`,
`intercept_p_value` — empty / `NaN` unless `compute_inference=True`. With
`penalty="none"` they match R `summary(glm(..., family = binomial))` and
`confint.default`.

**Example:**
```python
df.group_by("group").agg(
    ps.logistic_regression("success", "x1", "x2", penalty="l2", C=0.5).alias("model")
)
```

---

## `poisson`

Poisson regression for count data.

```python
ps.poisson(
    y: Union[pl.Expr, str],  # Non-negative counts
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output)

---

## `negative_binomial`

Negative Binomial regression for overdispersed count data.

```python
ps.negative_binomial(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    theta: float | None = None,  # Dispersion; None = estimate
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
    estimate_dispersion: bool = False,
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output)

**`estimate_dispersion`** (default `False`): scales the coefficient `std_error` by
the Pearson chi2/df dispersion estimate, matching R `summary.glm` for
negative-binomial fits (anofox-regression 0.5.15 #49). With the default `False`,
dispersion is fixed at `1.0` (R's own default). Also available on
`negative_binomial_summary`, `negative_binomial_predict`, and
`negative_binomial_formula`. See [NegativeBinomial](../classes/glm.md#negativebinomial)
for the full R-validated reference values. Note: `negative_binomial_predict` has
**no** `theta` kwarg — theta is always estimated for the predict path.

---

## `tweedie`

Tweedie GLM for flexible variance structures.

```python
ps.tweedie(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    var_power: float = 1.5,      # 0=Gaussian, 1=Poisson, 2=Gamma, 3=InvGaussian
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
    link_power: float | None = None,  # 0.11.0: η = μ^q (0 = log); None = canonical 1 - var_power
) -> pl.Expr
```

`link_power` is also accepted by `tweedie_summary` and `tweedie_predict` (R
`statmod::tweedie(var.power, link.power)`).

**Returns:** See [GLM Output](../outputs.md#glm-output)

**Variance Power Interpretation:**
| var_power | Distribution |
|-----------|--------------|
| 0 | Gaussian (Normal) |
| 1 | Poisson |
| (1, 2) | Compound Poisson-Gamma |
| 2 | Gamma |
| 3 | Inverse Gaussian |

**`aic`/`bic` are `NaN` for non-closed-form `var_power`.** A closed-form Tweedie
density (and therefore a well-defined likelihood) exists only for `var_power` in
`{0.0, 1.0, 2.0, 3.0}`. The default `var_power=1.5` (compound Poisson-Gamma) has no
closed-form density, so `aic`/`bic` are `NaN` by design — this is not a bug. See
[GLM Output](../outputs.md#glm-output) and [Tweedie](../classes/glm.md#tweedie)
for the full behaviour.

---

## `gamma`

Gamma GLM (variance `φ μ²`, strictly positive response), as R
`glm(family = Gamma(link = "log"))` (0.11.0). Equal to `tweedie(var_power=2)` and to the
[`Gamma`](../classes/glm.md#gamma) class; `gamma_summary` and `gamma_predict` mirror
`poisson_summary` / `poisson_predict` (including `se=True`).

```python
ps.gamma(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,
    with_intercept: bool = True,
    link_power: float = 0.0,     # 0 = log (default), -1 = inverse (canonical), 1 = identity
) -> pl.Expr
ps.gamma_summary("cost", "x1", "x2")                    # term, estimate, std_error, statistic, p_value
ps.gamma_predict("cost", "x1", "x2", interval="confidence", se=True)   # prefix "gamma"
```

**Returns:** See [GLM Output](../outputs.md#glm-output). Validated against R `glm`
(coefficients, `summary` table, `predict(se.fit = TRUE)`, AIC).

---

## `probit`

Probit regression for binary classification.

```python
ps.probit(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output)

---

## `cloglog`

Complementary log-log regression for binary classification.

```python
ps.cloglog(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](../outputs.md#glm-output)

---

## Regularization

All GLM models support L2 (Ridge) regularization via the `lambda_` parameter:

```python
# Unregularized logistic regression
ps.logistic("y", "x1", "x2")

# Ridge-regularized logistic regression
ps.logistic("y", "x1", "x2", lambda_=1.0)
```

Regularization helps with:
- Preventing overfitting
- Stabilizing estimation when predictors are correlated
- Handling quasi-separation in binary response models

---

## See Also

- [Linear Models](linear.md) - Standard linear regression
- [ALM](alm.md) - Augmented Linear Model with 24+ distributions
- [Diagnostics](diagnostics.md) - Quasi-separation detection
