# GLM Model Classes

Direct GLM model access outside of Polars expressions.

All GLM classes (`Logistic`, `Poisson`, `NegativeBinomial`, `Tweedie`, `Probit`, `Cloglog`) accept a `lambda_=0.0` kwarg for L2 (ridge) penalty applied inside the IRLS update. The sklearn-style [`LogisticRegression`](#logisticregression) class exposes the same penalty via `C = 1 / lambda_` and an explicit `penalty` choice.

## Common Interface

```python
from polars_statistics import Logistic, Poisson, NegativeBinomial, Tweedie, Probit, Cloglog

model = Logistic(with_intercept=True)
model.fit(X, y)

# Properties
model.coefficients      # np.ndarray
model.intercept         # float or None
model.deviance          # float
model.null_deviance     # float
model.aic               # float
model.bic               # float
model.model_info         # dict — {"model_type": str, "family": str | None, "link": str}

# Predict
predictions = model.predict(X_new)
probs = model.predict_proba(X_new)  # For classification models
```

**Inference getters (every GLM class):** `std_errors`, `t_statistics` (Wald z, normal
reference for `Logistic`/`Probit`/`Cloglog`/`LogisticRegression`; t on the residual df for
`Poisson`/`NegativeBinomial`/`Tweedie`/`Gamma`, matching R's `summary.glm`), `p_values`,
`conf_interval_lower`, `conf_interval_upper` (feature coefficients), plus
`intercept_std_error`, `intercept_t_statistic`, `intercept_p_value`, `intercept_conf_interval`
for the intercept term — read directly from upstream's `GlmInferenceResult`, never
recomputed locally. Every getter is `None` unless `compute_inference=True` (and the
`intercept_*` getters are additionally `None` without an intercept). `confidence_level`
(default `0.95`) controls the width of every `conf_interval_*`/`intercept_conf_interval`.
R equivalent: `summary.glm`'s coefficient table / `confint.default`.

**`compute_inference`/`confidence_level` constructor kwargs:** available on `Logistic`,
`Poisson`, `Probit`, `Cloglog`, `NegativeBinomial`, `Tweedie`, `Gamma`, `LogisticRegression`,
and `PenalizedGLM` (not `GLMM`/`PSpline`, which have no such kwarg).
`compute_inference=False` skips the inference computation entirely (every getter above
returns `None`), which is faster when only `coefficients`/`predict` are needed.
Probit/Cloglog/NegativeBinomial/Tweedie/Gamma gained these two kwargs in 0.8.0 (Logistic,
Poisson, and LogisticRegression already had them).

**`.augment(x, y, residual_type=None)`:** `Logistic`, `Poisson`, `Probit`, `Cloglog`,
`LogisticRegression`, `NegativeBinomial`, `Tweedie`, `Gamma` and (0.11.0) `PenalizedGLM`
(not `GLMM` or `PSpline`) expose R `broom::augment`-style per-observation diagnostics (`fitted`,
`residual`, `std_residual`, `stud_residual`, `leverage`, `cooks_d`, `dffits`, plus a trailing
`resid_type` key) as a `dict` of numpy arrays — see
[`ps.augment`](../regression/diagnostics.md#augment-per-observation-diagnostics) for the full
field semantics and R equivalence. The instance's own fitted parameters (link, `theta`,
`var_power`, etc.) are always used, so `.augment()` always describes exactly what that
instance was fit with.

### Prediction standard errors (`predict_se`)

`Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`, `Tweedie` and `Gamma`
(like `OLS`/`WLS`/`Ridge`) have

```python
out = model.predict_se(x_new, level=0.95, interval="confidence", scale="response")
# dict: fit, se_fit, lower, upper (arrays), df (inf), residual_scale (None),
#       level, interval, scale
```

R `predict.glm(newdata, se.fit = TRUE, type = ...)`: on the link scale `se_fit` is
`sqrt(x0' V x0)` (V includes the dispersion where it is estimated); on the response scale
it is the delta-method `|dμ/dη| · se_link`. The interval is built on the link scale with
the normal quantile and mapped through the inverse link (`linkinv(η ∓ z·se_link)`, so it
stays inside the range of the mean). `interval="prediction"` raises `ValueError` (not
defined for GLMs). Needs `compute_inference=True` (the default). Validated against R
`predict.glm` to 1e-6 (binomial, Poisson, Gamma, Tweedie) and `MASS::glm.nb` to 1e-5.
The `*_predict` expressions take `se=True` for the same standard error as a trailing
`{name}_se` field (see [Summary & Prediction](../regression/summary-predict.md)).

### Prior weights and quasi-Poisson

`Poisson`, `Gamma` and `Tweedie` take optional prior weights in `fit(x, y, weights=None)`
(R `glm(weights = )`; non-negative, weight-0 rows do not contribute). `Poisson` also takes
`estimate_dispersion=False`: `True` estimates the dispersion as Pearson χ²/df and scales
the covariance — R `glm(family = quasipoisson)` (same coefficients); the value used is
the `dispersion` getter (1 by default). Validated against R `glm` to 1e-6.

### Cluster-robust covariance and likelihood inference (0.11.0)

Every classic GLM class (`Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`,
`Gamma`, `Tweedie`) has:

```python
model.cluster_vcov(X, y, clusters, cluster_type="hc0", cadjust=True)
# (p+1, p+1) sandwich::vcovCL(glm, cluster = , type = ) — clusters 1-D, or 2-D (n, d) for
# multi-way clustering; "hc0" (vcovCL's GLM default) or "hc1"
full.lr_test(reduced)        # {statistic, df, p_value} — anova(reduced, full, test = "LRT")
model.model_lr_test()        # vs the intercept-only model ("Model L.R.")
model.profile_confint(X, y, level=0.95, offset=None)   # (p+1, 2) — confint(glm), R >= 4.4
model.score_test(X, y, X_add, offset=None)
# {statistic, df, p_value, z} — anova(fit, fit + X_add, test = "Rao"); z = statmod::glm.scoretest
model.wald_test(C, rhs=None, vcov=None)
# Wald χ² of C β = r on (intercept, coefficients); vcov= e.g. a cluster_vcov
```

The LR statistic is `(D_reduced − D_full)/φ` (φ = 1 for binomial / Poisson; the full
fit's Pearson dispersion for Gamma / Tweedie; `−2 log L` difference for
`NegativeBinomial`). `profile_confint` and `score_test` refit the unpenalized GLM of the
same family and link on `X` / `y` (pass the fit's `offset`; prior weights are taken from
the fit; `NegativeBinomial` holds `theta` at its estimate). `PenalizedGLM.cluster_vcov(X,
y, clusters, ...)` gives the sandwich of the (penalized) estimating equation and
`AFT.cluster_vcov(X, time, event, clusters, cluster_type="hc0", cadjust=False)`
reproduces `survreg(..., cluster = id)`; `AFT` also has `lr_test` / `model_lr_test`. For
data-free tests see [`ps.wald_test`](../regression/inference.md#wald_test) and the
expressions [`ps.lr_test`, `ps.glm_score_test`, `ps.profile_confint`](../regression/inference.md#lr_test).
Validated against upstream `r_validation_cluster` (vcovCL, survreg) and
`r_validation_likelihood` (anova LRT / Rao, glm.scoretest, confint).

### Missing values (`na_action`, 0.11.0)

Every classic GLM class takes `na_action=` (`"omit"` default, `"exclude"`, `"fail"`,
`"pass"`; R `na.action`) and has `na_action`, `n_na_removed`, `residuals` (response) and
`fitted_values` getters; under `"exclude"` the residual accessors are NaN-padded to the
input rows. See [Missing values: `na_action`](linear.md#missing-values-na_action-0110).

### Offsets, prior weights, covariance and residuals (0.11.0)

Every classic GLM class (`Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`,
`Gamma`, `Tweedie`) accepts a per-row **offset** on the linear predictor,
`η = Xβ + offset` (R `glm(y ~ x + offset(o))`; e.g. `log(exposure)` for rates), and the
binomial classes now also accept **prior weights** (`weights` = numbers of trials with `y`
a proportion is R `glm(cbind(s, f) ~ x)`):

```python
model.fit(X, y, weights=None, offset=None)   # NegativeBinomial: fit(X, y, offset=None)
model.predict(X_new, offset=new_offset)      # mean; offset omitted means 0
model.predict_proba(X_new, offset=...)       # Logistic / Probit / Cloglog
model.predict_linear(X_new, offset=...)      # Xβ + offset (Logistic/Probit/Cloglog/Poisson/NegativeBinomial)
model.predict_eta(X_new, offset=...)         # Gamma / Tweedie

model.vcov()              # (p+1, p+1) φ̂ (XᵀWX)⁻¹, intercept first — R vcov(glm); None without inference
model.family              # {"name": ..., "link": ..., + theta / var_power / link_power}
model.prior_weights       # np.ndarray | None (not NegativeBinomial)
model.converged           # bool
model.pearson_residuals   # √w (y − μ)/√V(μ)  — R residuals(type = "pearson")
model.deviance_residuals  # R residuals(type = "deviance")
model.working_residuals   # (y − μ) g'(μ)     — R residuals(type = "working")
```

`LogisticRegression` also has `vcov()`. New constructor options:

| Class | Option | Meaning |
|---|---|---|
| all seven | `error_on_non_convergence=True` | `False` keeps the last IRLS iterate and sets `converged=False` instead of raising |
| `Poisson` | `link="log"` | `"identity"` / `"sqrt"` (R `poisson(link = )`) |
| `Gamma` | `link_power=None` | power link `η = μ^q`: `0` log (default), `-1` inverse (canonical), `1` identity |
| `NegativeBinomial` | `theta_max_iter=None`, `theta_tolerance=None` | θ-estimation controls (upstream defaults 25, 1e-6) |

`NegativeBinomial` also has `overdispersion_ratio` (`1 + μ̄/θ`). Validated against R
`glm` / `MASS::glm.nb` / `statmod::tweedie` (offset + weights, every link) to 1e-6
(`glm.nb` 1e-5) and against upstream `r_validation_glm_vcov` for `vcov()`.

**`model_info` (0.8.0):** every class on this page (`Logistic`, `Poisson`, `Probit`, `Cloglog`,
`NegativeBinomial`, `Tweedie`, `Gamma`, `LogisticRegression`, `PenalizedGLM`, `GLMM`, `PSpline`)
exposes `model_info -> dict` — `{"model_type": str, "family": str | None, "link": str}`. The
`model_type` distinguishes classes that share a family/link — e.g. `Logistic`/`Probit`/
`Cloglog` all report `family="binomial"` but `model_type` `"binomial"` with `link` `"logit"`/
`"probit"`/`"cloglog"` respectively, while `LogisticRegression` reports `model_type="logistic"`
(the separate sklearn-style solver). See [Linear Model Classes](linear.md#model_info) for the
full cross-family `model_type` table.

---

## Logistic

Logistic regression for binary classification.

```python
from polars_statistics import Logistic

model = Logistic(
    lambda_: float = 0.0,  # L2 regularization
    with_intercept: bool = True,
)
model.fit(X, y)  # y: binary (0/1)

predictions = model.predict(X_new)      # Class predictions
probabilities = model.predict_proba(X_new)  # Probability estimates
```

---

## LogisticRegression

Sklearn-style logistic regression. Distinct from [`Logistic`](#logistic): uses inverse-strength regularization `C = 1 / lambda_` and an explicit `penalty` choice.

```python
from polars_statistics import LogisticRegression

model = LogisticRegression(
    penalty: str = "l2",                # "l2" or "none"
    C: float = 1.0,                     # Inverse of regularization strength
    threshold: float = 0.5,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)                         # y: binary (0/1)

# Methods
classes      = model.predict(X_new)             # 0/1 predictions
probs        = model.predict_proba(X_new)       # Probability estimates
scores       = model.decision_function(X_new)   # Linear scores (log-odds)
accuracy     = model.score(X_new, y_new)        # Mean accuracy

# Properties
model.coefficients    # np.ndarray
model.intercept       # float or None
model.n_iter          # int — IRLS iterations until convergence
```

---

## Poisson

Poisson regression for count data.

```python
from polars_statistics import Poisson

model = Poisson(
    lambda_: float = 0.0,
    with_intercept: bool = True,
    estimate_dispersion: bool = False,   # True: quasi-Poisson
)
model.fit(X, y, weights=None)  # y: non-negative counts
model.dispersion               # 1, or Pearson χ²/df with estimate_dispersion=True
```

---

## NegativeBinomial

Negative Binomial regression for overdispersed count data.

```python
from polars_statistics import NegativeBinomial

model = NegativeBinomial(
    theta: float | None = None,  # Dispersion; None = estimate
    estimate_theta: bool = True,
    lambda_: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,           # R glm.control epsilon (was 1e-6 before 0.10)
    estimate_dispersion: bool = False,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)

# Additional properties
model.theta_estimated  # Estimated dispersion parameter (theta)
model.dispersion       # float — SE-scaling dispersion factor (see below)
```

**`compute_inference`/`confidence_level` (0.8.0):** see [Common Interface](#common-interface) above.

**`estimate_dispersion`** (default `False`): controls the dispersion factor used to
scale the coefficient standard errors — **not** the negative-binomial `theta`
(overdispersion) parameter, which is always estimated/used as usual via
`theta`/`estimate_theta`. With the default `estimate_dispersion=False`,
`model.dispersion == 1.0` and `std_errors` match R `summary.glm` / `MASS::glm.nb`'s
default (dispersion fixed at 1). With `estimate_dispersion=True`, `dispersion` is
the Pearson chi2/df estimate and `std_errors` are scaled by its square root —
validated against `MASS::glm.nb` 7.3.65 (dispersion `0.8951608253323096`); the
coefficient point estimates are unaffected either way.

**Behaviour change (anofox-regression 0.5.15 #49):** before this release, standard
errors were always scaled by the Pearson dispersion when it exceeded 1 — now the
default (`estimate_dispersion=False`) always uses dispersion 1, matching R's own
default and requiring the explicit opt-in for the previous behaviour.

**Also changed (0.5.14 #42):** `log_likelihood`/`aic` now match R's `glm`/`glm.nb`
values (the full negative-binomial log-likelihood, not a Gaussian approximation);
`aic` counts `theta` as an estimated parameter only when `estimate_theta=True`.

---

## Tweedie

Tweedie GLM for flexible variance structures.

```python
from polars_statistics import Tweedie

model = Tweedie(
    var_power: float = 1.5,
    link_power: float | None = None,  # None = canonical link (1 - var_power)
    lambda_: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,           # R glm.control epsilon (was 1e-6 before 0.10)
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)

model.std_errors  # np.ndarray | None — Pearson-dispersion SEs
model.p_values     # np.ndarray | None
model.aic          # float | None — see note below
model.bic          # float | None
model.intercept_std_error, model.intercept_t_statistic   # float | None
model.intercept_p_value, model.intercept_conf_interval   # float | None, tuple[float, float] | None
```

**`link_power`/`compute_inference`/`confidence_level` (0.8.0):** `link_power=None` (default)
uses the canonical link `1 - var_power`; pass an explicit value (e.g. `0.0` for the log link)
to override it — this is the same `link_power` kwarg `ps.augment(model="tweedie", ...)` uses
to reproduce a specific fit. `compute_inference`/`confidence_level` — see
[Common Interface](#common-interface) above. `Tweedie` also exposes `.gamma()`,
`.gaussian()`, `.inverse_gaussian()` builder methods that return a new `Tweedie` fixed to
`var_power` `2.0`/`0.0`/`3.0` respectively, with the same `with_intercept`/`max_iter`/`tol`/
`lambda_`/`compute_inference`/`confidence_level` kwargs.

**`aic`/`bic` are `NaN` for non-closed-form `var_power`.** A closed-form Tweedie
density (hence a well-defined likelihood and `aic`/`bic`) exists only for
`var_power` in `{0.0, 1.0, 2.0, 3.0}` (Gaussian, Poisson, Gamma, Inverse Gaussian).
The default `var_power=1.5` (compound Poisson-Gamma) has **no** closed-form
density, so `aic`/`bic` are `NaN` by design — not a bug. `std_errors`/`p_values`
use the Pearson-dispersion estimate and are populated regardless of `var_power`.

**`p_values` since 0.8.0 (anofox-regression 0.5.20 #66):** every Wald `p_value`
(Tweedie and Gamma included) is a t-statistic on the residual df, exactly as R's
`summary.glm`, computed via the survival function so it never underflows to
exactly 0. Previously Tweedie/Gamma `p_values` could be `None`/`NaN`.

---

## Probit

Probit regression for binary classification.

```python
from polars_statistics import Probit

model = Probit(
    lambda_: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,         # R glm.control epsilon (was 1e-6 before 0.10)
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)  # y: binary (0/1)
```

**`compute_inference`/`confidence_level` (0.8.0):** see
[Common Interface](#common-interface) above — `std_errors`/`t_statistics`/`p_values`/
`conf_interval_lower`/`conf_interval_upper`/`intercept_std_error`/`intercept_t_statistic`/
`intercept_p_value`/`intercept_conf_interval` are populated by default.

**Standard error precision since 0.8.0 (anofox-regression 0.5.20 #66):** the probit
link now uses `statrs`'s `erfc`/`erfc_inv` instead of an Abramowitz-Stegun
approximation, so `std_errors` (and the derived `t_statistics`/`p_values`) match
R's `summary.glm(binomial(link = "probit"))` to full precision — previously off in
the 5th digit.

---

## Cloglog

Complementary log-log regression for binary classification.

```python
from polars_statistics import Cloglog

model = Cloglog(
    lambda_: float = 0.0,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,         # R glm.control epsilon (was 1e-6 before 0.10)
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)  # y: binary (0/1)
```

**`compute_inference`/`confidence_level` (0.8.0):** see [Common Interface](#common-interface) above.

---

## Gamma

Gamma GLM (log link) for positive, right-skewed response data. Suitable for cost, duration,
or concentration data where variance scales with the mean squared.

```python
from polars_statistics import Gamma

model = Gamma(
    lambda_: float = 0.0,        # L2 regularization
    with_intercept: bool = True,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
model.fit(X, y)   # y: strictly positive

# Properties
model.coefficients      # np.ndarray
model.intercept         # float or None
model.converged         # bool
model.std_errors        # np.ndarray | None — Pearson-dispersion SEs (matching R summary.glm)
model.p_values           # np.ndarray | None
model.aic               # float | None — always closed-form for Gamma (var_power is fixed at 2)
model.bic               # float | None
model.intercept_std_error, model.intercept_t_statistic   # float | None (0.8.0)
model.intercept_p_value, model.intercept_conf_interval   # float | None, tuple[float, float] | None (0.8.0)

# Predict
predictions = model.predict(X_new)      # Predicted means (exp(X @ coef + intercept))
eta = model.predict_eta(X_new)           # Linear predictor (log scale)
```

**Pearson-dispersion standard errors (anofox-regression 0.5.14 #43):** `std_errors`
now match R `summary.glm(family = Gamma)`'s Pearson chi2/df dispersion estimate
(previously a different scaling). Unlike the generic `Tweedie` class, `Gamma` has
no `var_power` parameter — its variance function is fixed at the Gamma case
(`var_power = 2`), so `aic`/`bic` are always well-defined (never `NaN`).

**Example:**
```python
import numpy as np
from polars_statistics import Gamma

X = np.column_stack([np.random.normal(0, 1, 200)])
y = np.exp(0.5 * X[:, 0] + np.random.normal(0, 0.3, 200))

model = Gamma()
model.fit(X, y)
print(f"AIC: {model.aic:.4f}, std_errors: {model.std_errors}")
```

---

## PenalizedGLM

Family-generic penalized GLM (IRLS with explicit priors) — one engine shared by Poisson,
Binomial, Logistic, Negative Binomial, Gamma and Tweedie. Without priors and with
`lambda_ = 0.0` this is a plain maximum-likelihood GLM matching R's `glm` / `MASS::glm.nb`;
with Gaussian priors it returns the posterior mode (as `arm::bayesglm` with fixed prior
scales). See [Penalized GLM](../regression/penalized-glm.md) for the full families/links,
dispersion, priors, and covariance-type semantics.

```python
from polars_statistics import PenalizedGLM

model = PenalizedGLM(
    family="poisson",             # "poisson", "binomial", "logistic", "negative_binomial", "gamma", "tweedie"
    link=None,                    # defaults to the family's canonical link
    theta=None,                   # Negative Binomial dispersion; None = estimated
    power=None,                   # Tweedie variance power in [1, 2]; default 1.5
    threshold=0.5,                # Logistic classification threshold
    lambda_=0.0,                  # Uniform L2 ridge penalty
    estimate_dispersion=False,    # Poisson-only quasipoisson scaling
    priors=None,                  # per-coefficient priors (flat / normal / laplace)
    vcov_type="laplace",          # "laplace", "sandwich", "naive"
    add_intercept=True,
    max_iter=100,
    tol=1e-8,
    compute_inference=True,
    confidence_level=0.95,
)
model.fit(x, y, offset=None)
predictions = model.predict(x_new, offset=None)   # response scale
eta = model.predict_linear(x_new)                 # linear predictor
```

### Fit statistics

```text
model.coefficients      # np.ndarray — NaN for columns dropped as constant/aliased
model.intercept         # float | None
model.family            # str — lower-case family name
model.link              # str — lower-case link name
model.deviance           # float
model.null_deviance      # float
model.pseudo_r_squared   # float — 1 - deviance / null_deviance
model.log_likelihood     # float
model.aic                # float
model.bic                # float
model.dispersion         # float — see Dispersion below
model.theta              # float | None — Negative Binomial only
model.accuracy           # float | None — Logistic only
model.iterations         # int
model.converged          # bool
model.n_observations     # int — rows with a non-finite y/x/offset are dropped
```

### Inference

```text
model.std_errors, model.z_values, model.p_values              # np.ndarray | None — feature coefficients
model.conf_interval_lower, model.conf_interval_upper            # np.ndarray | None

model.intercept_std_error, model.intercept_z_value              # float | None — read directly
model.intercept_p_value, model.intercept_conf_interval          # from upstream's GlmInferenceResult,
                                                                  # never recomputed
```

Every inference getter is `None` unless `compute_inference=True` (and the `intercept_*`
getters are additionally `None` without an intercept).

### Covariance

```text
model.vcov                # np.ndarray | None — scaled so sqrt(diag(vcov)) == std_errors (like R's vcov(glm))
model.information          # np.ndarray | None — upstream's unscaled penalized observed information
model.matrix_parameters    # list[int | None] | None — None = intercept row/column, int = feature index
```

`vcov` is scaled by `dispersion` for every family except Negative Binomial (whose `dispersion`
getter reports `theta`, not a covariance scale, so no scaling is applied there).

### Separation and fitted values

```text
model.has_separation         # bool — family="binomial"/"logistic" only; always False otherwise
model.separated_predictors   # list[int] — 0-based feature indices involved
model.separation_warning     # str | None
model.fitted_values           # np.ndarray — fitted means over the rows used
model.valid_rows               # list[int] — indices into the original rows that were used
```

### Diagnostics and prediction SEs (0.11.0)

```python
model.augment(x, y, residual_type=None)      # broom::augment dict, as the GLM classes
model.predict_se(x_new, offset=None, level=0.95, interval="confidence", scale="response")
model.partial_residuals(x, y)                # R residuals(glm, type = "partial")
```

`augment` needs an unpenalized fit (`lambda_=0`, flat priors); `predict_se` uses the
`vcov_type` covariance and needs `compute_inference=True`. Validated against R
`glm` (`rstandard`, `rstudent`, `hatvalues`, `cooks.distance`, `predict.glm(se.fit = TRUE)`
with an offset, `residuals(type = "partial")` for Poisson+offset, binomial, Gamma and
`MASS::glm.nb`).

### Example

```python
import numpy as np
from polars_statistics import PenalizedGLM

np.random.seed(0)
n = 80
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
mu = np.exp(0.3 + 0.5 * x1 - 0.2 * x2)
y = np.random.poisson(mu).astype(float)
X = np.column_stack([x1, x2])

model = PenalizedGLM(family="poisson", estimate_dispersion=True).fit(X, y)
print(model.coefficients, model.intercept)
print(model.dispersion, model.aic, model.bic)
print(model.matrix_parameters, model.vcov.shape)
```

**Validated against R `glm` / `MASS::glm.nb` / `negative.binomial(theta)`** on the
`anofox-regression` 0.5.22 R reference fixture.

**See Also:** [Survival (AFT)](survival.md) · [Penalized GLM expressions](../regression/penalized-glm.md)

---

## GLMM

Generalized Linear Mixed Model — extends GLM with random effects for grouped/clustered data.
`GLMM` cannot be constructed directly; use one of the six family factory methods below, each
of which returns a new (unfitted) `GLMM`.

```python
from polars_statistics import GLMM

model = GLMM.gaussian(
    with_intercept: bool = True,
    reml: bool = True,              # REML vs ML; default differs per family — see below
    max_iter: int = 100,
    tol: float = 1e-8,
    random_intercept: bool = True,
    random_slopes: list[int] | None = None,          # feature indices with a random slope
    random_slopes_per_factor: dict | None = None,    # per-factor random slopes (crossed fits)
    theta_max: float = 1000.0,       # upper bound for the variance-component search
    satterthwaite: bool = False,     # gaussian() only: lmerTest Satterthwaite df
    n_agq: int = 0,                  # non-Gaussian: lme4 nAGQ (0, 1, or >1 quadrature nodes)
)
model.fit(x, y, group, offset=None)              # group: 1D array of group labels (int or str)
model.fit_crossed(x, y, groups, offset=None)      # groups: list of 1D arrays, one per factor
predictions = model.predict_fixed(x, offset=None)  # fixed-effects-only prediction

# Properties
model.coefficients          # np.ndarray — fixed effects (alias: fixed_effects)
model.intercept             # float or None
model.random_effects        # dict — per-group random intercept estimates
model.n_observations        # int
model.n_groups              # int
model.model_info            # dict — {"model_type": "glmm", "family": str, "link": str}

# Wald inference
model.z_values               # np.ndarray — fixed_effects / std_errors
model.p_values                # np.ndarray — 2 * (1 - Phi(|z|))
model.conf_int(level=0.95)   # tuple[np.ndarray, np.ndarray] — (lower, upper)

# Covariance, Satterthwaite and random-effect SEs
model.vcov                       # (p, p) fixed-effect covariance (lme4 vcov())
model.satterthwaite_df           # np.ndarray | None — GLMM.gaussian(satterthwaite=True)
model.inference(ddf="wald", level=0.95)   # dict: std_errors, statistics, df, p_values,
                                          #       conf_low, conf_high
model.random_effects_se          # conditional SE of each random-intercept BLUP

# Fit criteria, fitted values and residuals (0.11.0)
model.aic, model.bic             # R AIC() / BIC() of the lme4 fit
model.n_parameters               # df of lme4's logLik
model.n_observations, model.df_residual
model.sd_random, model.var_random            # random-intercept SD / variance
model.fitted_values              # conditional, g⁻¹(x'β + z'b + offset) — lme4 fitted()
model.fitted_population          # g⁻¹(x'β + offset), random effects at 0
model.residuals                  # y − fitted — residuals(type = "response")
model.pearson_residuals          # (y − μ)/√V(μ) (not divided by σ)
lo, hi = model.random_effects_conf_int(level=0.95)       # (n_groups, q) BLUP intervals
model.factor_random_effects_conf_int(f, level=0.95)      # crossed fits; None otherwise
model.factor_random_effects_se_matrix(f)
model.random_effects_se_matrix   # (n_groups, q) conditional SEs of all BLUPs
```

**Satterthwaite inference:** `GLMM.gaussian(satterthwaite=True)` computes Satterthwaite
degrees of freedom for the fixed effects (intercept first); `inference(ddf="satterthwaite")`
gives t statistics, t p-values and t intervals, as `lmerTest`'s
`summary(lmer(...), ddf = "Satterthwaite")` (validated against lmerTest 3.2: df to 1e-3,
SEs / t to 1e-5). `ddf="wald"` (any family) gives lme4's z inference. The Satterthwaite
option is ignored by the non-Gaussian families. `random_effects_se` is lme4's
`ranef(condVar = TRUE)` conditional SD (`sqrt(postVar)`, validated to 1e-5).

**Family factories:** `GLMM.gaussian(...)` (`reml=True` default), `GLMM.poisson(...)`,
`GLMM.binomial(...)`, `GLMM.gamma(...)` (log link), `GLMM.tweedie(power=1.5, ...)` (log link),
`GLMM.negative_binomial(nb_theta=None, ...)` (log link; `nb_theta=None` estimates it, matching
`glmer.nb`) — all `reml=False` by default except `gaussian`. Each accepts the same
`with_intercept`/`max_iter`/`tol`/`random_intercept`/`random_slopes`/
`random_slopes_per_factor`/`theta_max` structural kwargs, validated by one shared internal
constructor (mutual exclusivity of `random_slopes`/`random_slopes_per_factor`, no-intercept-
no-slope, `theta_max` bounds — invalid combinations raise `ValueError`, never panic).

**`offset` (0.8.0):** `fit`/`fit_crossed`/`predict_fixed` all accept `offset=None` — a known
per-observation quantity added to the linear predictor on the link scale (coefficient fixed at
`1`), matching `offset()` in an `lme4` formula for every family.

**`random_slopes_per_factor` (0.8.0):** gives each crossed factor (from `fit_crossed`) its own
independent random slopes, matching `lme4`'s `(x | a) + (1 | b)` syntax. It is a list of
per-factor feature-index lists, positionally aligned with `fit_crossed`'s `groups` argument —
e.g. `random_slopes_per_factor=[[0], []]` with `groups=[factor_a, factor_b]` gives `factor_a`
a random slope on feature `0` while `factor_b` keeps only a random intercept. A single-factor
fit has no "per factor" distinction, so the factor accessors below return `None`.

**lme4-validated getters (0.8.0):** `nb_theta` (vs. the common `theta` dispersion getter —
`nb_theta` is `None` for every non-negative-binomial family), `random_cov` (the
random-effects covariance matrix), `random_effects_matrix` (BLUPs, one row per group/factor
level), `random_corr` (correlation matrix derived from `random_cov`), `n_random_effects`,
`n_factors` (`1` for a single-factor `fit`, more for `fit_crossed`), `is_reml`.

**Per-factor accessors (0.8.0, crossed fits only):** `factor_random_cov(f)`,
`factor_random_sd(f)`, `factor_random_effects_matrix(f)` — each takes a 0-based factor index
`f` and returns `None` for a single-factor fit or an out-of-range index. `factors()` lists
each factor's metadata as `list[dict]`.

**Wald inference** matches `lme4`'s standard inference (validated against `lme4`
2.0.1): `z_values == fixed_effects / std_errors`; `conf_int(level)`'s midpoint
equals `fixed_effects` and its half-width equals `z_(1-alpha/2) * std_errors`
(e.g. `1.959963984540054 * std_errors` for the default `level=0.95`). Invalid
`level` values (`0.0`, `1.0`, outside `(0, 1)`, or `NaN`) give all-`NaN` bounds.
`log_likelihood` for non-Gaussian families (`poisson`, `binomial`) now includes
the saturated-model term, matching `lme4`'s reported log-likelihood exactly.

**Validated against `lme4` 2.0.1** on `anofox-regression` 0.5.22's
`glmm_families_validation.rs` fixture: `negative_binomial`/`gamma`/`tweedie` families
(`glmer.nb`, `glmer(family=MASS::negative.binomial(theta))`, `glmer(Gamma(log))`,
`glmer(statmod::tweedie(power))`), `offset()`, and `random_slopes_per_factor` (`(x|a)+(1|b)`).

**Example — binomial family:**
```python
import numpy as np
from polars_statistics import GLMM

groups = np.repeat(np.arange(10), 20)   # 10 groups, 20 obs each
X = np.random.normal(0, 1, (200, 2))
y = (X[:, 0] + np.random.normal(0, 0.5, 200) > 0).astype(float)

model = GLMM.binomial()
model.fit(X, y, groups)
```

**Example — negative binomial with offset and crossed factors with per-factor slopes:**
```python
import numpy as np
from polars_statistics import GLMM

n = 200
X = np.random.normal(0, 1, (n, 1))
factor_a = np.repeat(np.arange(10), 20)
factor_b = np.tile(np.arange(4), 50)
offset = np.random.uniform(0.5, 2.0, n)
mu = offset * np.exp(0.3 + 0.5 * X[:, 0])
y = np.random.negative_binomial(5, 5 / (5 + mu)).astype(float)

model = GLMM.negative_binomial(random_slopes_per_factor=[[0], []])
model.fit_crossed(X, y, [factor_a, factor_b], offset=np.log(offset))
print(model.nb_theta, model.n_factors, model.factor_random_sd(0))
```

---

## PSpline

Penalized spline (P-spline) regression — fits a smooth function of one variable using
B-spline basis functions with a difference-based roughness penalty.

```python
from polars_statistics import PSpline

model = PSpline(
    n_basis: int = 0,             # Number of B-spline basis functions; 0 = automatic (≈ n/4, in [6, 40])
    penalty_order: int = 2,       # Order of the difference penalty (2 = mgcv default)
    lambda_: float | None = None, # Smoothing parameter; None = GCV selection
)
model.fit(x, y)   # x: 1-D array (n,) or 2-D array with exactly one column (n, 1); y: 1-D

# Properties
model.coefficients      # np.ndarray — B-spline coefficients
model.lambda_           # float — smoothing parameter used (GCV-selected or given)
model.edf               # float — effective degrees of freedom
model.r_squared         # float
model.rmse              # float
model.sigma2            # float — residual variance
model.knots             # np.ndarray — B-spline knot vector, length n_basis + 4 (0.11.0)
model.covariance        # np.ndarray — (n_basis, n_basis) Bayesian posterior covariance (0.11.0)

# Predict
smooth = model.predict(x_new)
band = model.predict_interval(x_new, level=0.95, interval="confidence")  # 0.11.0
# dict: fit, se, lower, upper — interval="prediction" adds sigma2 to the variance

# Rebuild a fitted spline from stored parts (0.11.0, static method)
restored = PSpline.from_parts(knots, coefficients, covariance, sigma2, edf, n_observations)
```

**`predict_interval` (0.11.0):** `se` is the Bayesian posterior standard error of the mean
(mgcv `predict.gam(se.fit = TRUE)`); `"prediction"` adds `sigma2`. The limits use a t
quantile with `n - edf` degrees of freedom.

**`PSpline.from_parts` (0.11.0):** rebuilds a fitted spline (anofox-regression
`FittedPSpline::from_parts`) from `knots` (`p + 4` strictly increasing values),
`coefficients` (`p >= 4`), the positive definite `p x p` `covariance`, `sigma2 > 0` and
`0 < edf < n_observations`. Predictions and intervals match the original fit; the fit
statistics (R², log-likelihood, `lambda_`) of the result are NaN.

**`lambda_` getter:** after `fit`, `model.lambda_` is the smoothing parameter actually
used — the GCV-selected value when constructed with `lambda_=None`, which matches mgcv's
`sp` of `gam(y ~ s(x, bs = "ps", k, m = c(2, m2)), method = "GCV.Cp")` (validated to
1e-3 on anofox-regression's mgcv fixture), or the given value.

**Example:**
```python
import numpy as np
from polars_statistics import PSpline

x = np.linspace(0, 2 * np.pi, 100).reshape(-1, 1)
y = np.sin(x.ravel()) + np.random.normal(0, 0.1, 100)

model = PSpline().fit(x, y)       # lambda_ chosen by GCV
print(model.lambda_, model.edf)
smooth = model.predict(x)

fixed = PSpline(n_basis=15, lambda_=0.1).fit(x, y)   # fixed basis size and penalty
```

---

## Class Summary

| Class | Parameters |
|-------|------------|
| `Logistic` | `lambda_`, `with_intercept` |
| `LogisticRegression` | `penalty`, `C`, `threshold`, `with_intercept`, `max_iter`, `tol`, `compute_inference`, `confidence_level` |
| `Poisson` | `lambda_`, `with_intercept` |
| `NegativeBinomial` | `theta`, `estimate_theta`, `lambda_`, `with_intercept` |
| `Tweedie` | `var_power`, `lambda_`, `with_intercept` |
| `Probit` | `lambda_`, `with_intercept` |
| `Cloglog` | `lambda_`, `with_intercept` |
| `Gamma` | `lambda_`, `with_intercept` |
| `PenalizedGLM` | `family`, `link`, `theta`, `power`, `threshold`, `lambda_`, `estimate_dispersion`, `priors`, `vcov_type`, `add_intercept`, `max_iter`, `tol`, `compute_inference`, `confidence_level` |
| `GLMM` | `family`, `link`, `with_intercept`, `max_iter`, `tol` |
| `PSpline` | `n_basis`, `penalty_order`, `lambda_` |

---

## See Also

- [Linear Model Classes](linear.md)
- [ALM Class](alm.md)
- [Survival (AFT) Model Classes](survival.md)
- [Penalized GLM expressions](../regression/penalized-glm.md)
