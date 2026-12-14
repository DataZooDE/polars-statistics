# Linear Model Classes

Direct model access outside of Polars expressions.

## Common Interface

All linear model classes share this interface:

```python
from polars_statistics import OLS, Ridge, ElasticNet, WLS, RLS, BLS, Quantile, Isotonic
from polars_statistics import TheilSen, RANSAC, BayesianRidge, ARD, LARS, PassiveAggressive, MomentAccumulator

# Fit
model = OLS(with_intercept=True, compute_inference=True)
model.fit(X, y)  # X: 2D numpy array, y: 1D numpy array

# Properties
model.coefficients      # np.ndarray
model.intercept         # float or None
model.r_squared         # float
model.adj_r_squared     # float
model.std_errors        # np.ndarray (if compute_inference=True)
model.p_values          # np.ndarray (if compute_inference=True)
model.aic               # float
model.bic               # float
model.model_info        # dict — see "model_info" below

# Predict
predictions = model.predict(X_new)
```

### `model_info`

Every class on this page (plus every [GLM Model Class](glm.md)) exposes
`model_info -> dict` — `{"model_type": str, "family": str | None, "link": str}` — read from
the fitted model's own upstream `HasModelInfo` implementation, raising if the model is unfit.
`family`/`link` default to `"gaussian"`/`"identity"` for classes without an explicit family
(e.g. `OLS`); some classes have no family concept at all (`family: None`).

| Class | `model_type` | `family` | `link` |
|-------|--------------|----------|--------|
| `OLS` | `"ols"` | `"gaussian"` | `"identity"` |
| `Ridge` | `"ridge"` | `"gaussian"` | `"identity"` |
| `ElasticNet` | `"elastic_net"` | `"gaussian"` | `"identity"` |
| `WLS` | `"wls"` | `"gaussian"` | `"identity"` |
| `RLS` | `"rls"` | `"gaussian"` | `"identity"` |
| `BLS` (`lower_bound`/`upper_bound` not both `0`/unbounded-below) | `"bls"` | `"gaussian"` | `"identity"` |
| `BLS(lower_bound=0.0)` (non-negative least squares) | `"nnls"` | `"gaussian"` | `"identity"` |
| `PLS` | `"pls"` | `"gaussian"` | `"identity"` |
| `Quantile` | `"quantile"` | `None` | `"identity"` |
| `Isotonic` | `"isotonic"` | `None` | `"identity"` |
| `Huber` | `"huber"` | `None` | `"identity"` |
| `TheilSen` | `"theil_sen"` | `None` | `"identity"` |
| `RANSAC` | `"ransac"` | `None` | `"identity"` |
| `BayesianRidge` | `"bayesian_ridge"` | `"gaussian"` | `"identity"` |
| `ARD` | `"ard"` | `"gaussian"` | `"identity"` |
| `LARS` | `"lars"` | `"gaussian"` | `"identity"` |
| `PassiveAggressive` | `"passive_aggressive"` | `None` | `"identity"` |

`BLS` reports `"nnls"` vs. `"bls"` per upstream's own bound-based dispatch (a pure
non-negativity constraint on every coefficient is treated as the NNLS special case) — this is
not a separate constructor kwarg, it is inferred from the `lower_bound`/`upper_bound` you pass.
See [GLM Model Classes](glm.md#common-interface) for the GLM-family `model_type`/`family`/
`link` table (`Logistic`/`Probit`/`Cloglog` share `family="binomial"` but differ by `link`).

### Missing values: `na_action` (0.11.0)

`OLS`, `WLS`, `Ridge`, `ElasticNet` and the classic GLMs (`Logistic`, `Probit`, `Cloglog`,
`Poisson`, `NegativeBinomial`, `Gamma`, `Tweedie`) take `na_action=` (R `na.action`,
anofox-regression `NaAction`) for rows of `X` / `y` with NaN:

| `na_action` | Behaviour |
|-------------|-----------|
| `None` (default) / `"omit"` | Fit the complete cases (`na.omit`); per-row accessors have the complete-case length. This is what a fit with NaN did before. |
| `"exclude"` | Same fit, but `residuals` / `fitted_values` (and the GLM `deviance_residuals`, `pearson_residuals`, `working_residuals`) are padded back to the input length with NaN (`na.exclude`). |
| `"fail"` | Raise `ValueError` on any NaN (`na.fail`). |
| `"pass"` | Hand the NaN to the solver. |

`model.na_action` returns the setting and `model.n_na_removed` the number of dropped rows.
Rows cannot be dropped when the fit has row-aligned `weights` or an `offset` (always the case
for `WLS`): with NaN present that raises, so clean all inputs first. Ridge, ElasticNet and the
GLM classes also gained `residuals` (response residuals) and `fitted_values` getters.
Validated against R `lm(..., na.action = na.exclude)` and `glm(..., family = poisson,
na.action = na.exclude)` (anofox-regression v0.12.2 `issue205_na_exclude`). The expressions keep
their own `null_policy`.

---

## OLS

Ordinary Least Squares.

```python
from polars_statistics import OLS

model = OLS(
    with_intercept: bool = True,
    compute_inference: bool = True,
    alias_tolerance: float = 1e-7,
    rank_tolerance: float = 1e-10,   # 0.11.0
)
model.fit(X, y)

# Inference getters (populated when compute_inference=True)
model.intercept_std_error, model.intercept_t_statistic   # float | None
model.intercept_p_value, model.intercept_conf_interval    # float | None, tuple[float, float] | None
model.conf_interval_lower, model.conf_interval_upper      # np.ndarray | None — feature coefficients

# Per-observation diagnostics
diag = model.augment(X, y, residual_type=None)   # dict: fitted/residual/std_residual/
                                                   # stud_residual/leverage/cooks_d/dffits/
                                                   # loo_residual/loo_fitted/approx_loo_*/resid_type
```

**`alias_tolerance`** (default `1e-7`, R `lm`'s own tolerance): see
[Rank-deficient designs](#rank-deficient-designs-ols-wls) below.

**`rank_tolerance`** (0.11.0, default `1e-10`): the numerical-rank threshold of the
`"svd"` / `"cholesky"` solvers (relative to the largest singular value / pivot) and of
the constant-column check (anofox-regression `OlsRegressorBuilder::rank_tolerance`). The
R-`lm` aliasing test of the default QR solver is governed by `alias_tolerance`.

**`.augment(x, y, residual_type=None)`:** R `broom::augment`-style per-observation
diagnostics — see [`ps.augment`](../regression/diagnostics.md#augment-per-observation-diagnostics)
for the full field semantics; `residual_type` defaults to `"response"` for OLS/WLS.

### `variance_factor` / `leverage_new` (OLS, WLS, Ridge)

```python
model.variance_factor()       # np.ndarray | None — (p+1)x(p+1) with intercept, p x p without
model.leverage_new(x_new)     # np.ndarray — leverage h_ii for new rows
```

`variance_factor()` returns the matrix that, multiplied by the residual variance
(`inv(X'X)` for OLS, `inv(X'WX)` for WLS, the ridge sandwich `A @ X'X @ A'` for
Ridge), gives the coefficient covariance. Returns `None` when the model was fit
from moments (`fit_from_accumulator`) — the raw design matrix isn't available to
compute it.

`leverage_new(x_new)` computes the hat-matrix diagonal for new observations
(`x_new @ variance_factor() @ x_new.T`, diagonal only). Raises `ValueError` (never
a faer panic) when `x_new`'s column count doesn't match the fitted model's feature
count. Returns `NaN` for moments-fits (same reason as `variance_factor()`).

### Prediction standard errors, robust covariance and plot data (OLS, WLS)

New in the anofox-regression 0.12 surface. `x`/`y` are the training data
(no intercept column) unless noted.

```python
out = model.predict_se(x_new, level=0.95, interval="confidence", scale="response")
# dict: fit, se_fit, lower, upper (arrays), df, residual_scale, level, interval, scale

model.vcov()                                   # (p+1)x(p+1) σ²(X'X)⁻¹, intercept first
model.hc_vcov(x, hc_type="hc1")                # sandwich::vcovHC(fit, type = ...)
model.cluster_vcov(x, clusters, cluster_type="hc1", cadjust=True)
                                               # sandwich::vcovCL(fit, cluster = ...)
model.partial_residuals(x, y)                  # dict: terms, component, partial_residual
model.added_variable(x, y)                     # dict: terms, x_residual, y_residual, slope
model.press(x, y)                              # dict: press, press_rmse, loo_r_squared, n
```

- **`predict_se`** — R `predict.lm(newdata, se.fit = TRUE, interval = ..., level = ...)`.
  `se_fit` is the standard error of the fitted mean, `sqrt(x0' V x0)`, for both
  interval types; a `"prediction"` interval uses `sqrt(se_fit² + σ²)` (for WLS a new
  observation of weight 1, R's default `pred.var`). `df` is the residual df of the t
  quantile, `residual_scale` is σ. The same method exists on `Ridge` and on the GLM
  classes (see [GLM classes](glm.md#prediction-standard-errors-predict_se)). Validated
  against R to 1e-9.
- **`hc_vcov`** — heteroskedasticity-consistent covariance, `"hc0"`–`"hc3"`; for WLS the
  weighted sandwich. Matches `sandwich::vcovHC` to 1e-10. (`OLS.hc_inference` keeps
  returning the per-coefficient SE / t / p dict.)
- **`cluster_vcov`** — cluster-robust covariance. `clusters` is a 1-D integer array
  (one clustering dimension) or a 2-D `(n, d)` array (multi-way clustering by
  Cameron–Gelbach–Miller inclusion–exclusion); any integer labels. `cluster_type`
  `"hc0"`/`"hc1"`/`"hc2"`/`"hc3"` and `cadjust` are `vcovCL`'s `type` and `cadjust`;
  the default (`"hc1"`, `cadjust=True`) is Stata's CR1, `"hc0"` with `cadjust=False`
  is `rms::robcov`. Matches `vcovCL` to 1e-9.
- **`partial_residuals`** — component-plus-residual data, R
  `residuals(fit, type = "partial")` / `car::crPlots`: for each non-aliased column the
  component `b_j (x_j − mean(x_j))` (uncentred without an intercept) and
  `residual + component`, as `(n, n_terms)` arrays.
- **`added_variable`** — `car::avPlots` coordinates: `x_j` and `y` regressed on the other
  columns (weighted for WLS); `slope` equals the coefficient (Frisch–Waugh–Lovell).
- **`press`** — PRESS `Σ wᵢ (eᵢ / (1 − hᵢ))²`, `sqrt(PRESS / n)` and the predicted R²
  `1 − PRESS / SST`. NaN when a row has leverage 1. The per-row LOO residuals are the
  `loo_residual` / `loo_fitted` keys of `.augment()`.

```python
import numpy as np
from polars_statistics import OLS

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
firm = rng.integers(0, 25, size=200)
y = 1 + X @ [0.5, -1.0] + rng.normal(size=200)
m = OLS().fit(X, y)
se_cl = np.sqrt(np.diag(m.cluster_vcov(X, firm)))   # clustered SEs (intercept first)
band = m.predict_se(X[:5], interval="prediction", level=0.9)
```

### `fit_from_accumulator` (OLS)

Fit OLS from precomputed sufficient statistics held in a `MomentAccumulator`. Useful for
streaming or distributed workflows where raw data is unavailable at fit time.

```python
model = OLS(with_intercept=True, compute_inference=True)
model.fit_from_accumulator(accumulator)  # accumulator: MomentAccumulator
```

### Rank-deficient designs (OLS, WLS)

Since 0.8.0 (anofox-regression 0.5.21 #64), OLS and WLS alias rank-deficient designs
like R's `lm`: columns are kept in their given order, and a column that is a linear
combination of the intercept and the earlier kept columns gets a `NaN` coefficient
(`coefficients[j] = NaN`) and is excluded from `rank`/`n_parameters`. When two or more
columns are collinear, the **later** column in argument order is aliased — this holds
for every `solve_method` (`"qr"`, `"svd"`, `"cholesky"`) and is independent of column
scaling (a scaled copy, e.g. `x2 = 2 * x1`, aliases exactly like an exact duplicate).

Previously, `solve_method="svd"` silently returned a minimum-norm split of collinear
columns with no `NaN` flag, and `"qr"` aliased the *earlier* column of a collinear
pair — both now match `"cholesky"` and R's `dqrdc2` convention.

```python
model = OLS(solve_method="qr").fit(X, y)   # X columns 1 and 2 are collinear
model.coefficients  # e.g. [1.49, nan] — column 2 (the later one) is aliased
```

**`alias_tolerance`** (default `1e-7`, matching `anofox_regression::utils::LM_ALIAS_TOLERANCE`
and R `lm`'s own tolerance) controls how close to exactly collinear a column must be before it
is aliased: a **tighter** tolerance (smaller value) aliases more columns, a **looser**
tolerance (larger value) keeps more. The default reproduces the behaviour documented above
exactly.

---

## Ridge

Ridge regression (L2 regularization).

```python
from polars_statistics import Ridge

model = Ridge(
    lambda_: float = 1.0,
    with_intercept: bool = True,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    conditioning_aware: tuple[float, float] | None = None,  # (lambda_small, cond_threshold)
    solve_method: str | None = None,   # 0.11.0: "qr" (default), "svd", "cholesky"
    lambda_scaling: str = "raw",       # 0.11.0: "raw" or "glmnet"
)
model.fit(X, y)
model.effective_lambda      # λ actually used
model.vcov()                # 0.11.0: σ² · M, intercept first (np.ndarray | None)
model.select_lambda(X)      # 0.11.0: the λ a fit on X would use (no fit needed)
model.gram_condition_number(X)  # 0.11.0: κ(XᵀX) of the (centred) design
model.predict_se(x_new)     # as OLS.predict_se (sandwich variance)
model.loo(X, y)             # dict: leverage, loo_residual, loo_fitted, press, press_rmse,
                            #       loo_r_squared, n

# Inference (readable for the first time at lambda_ > 0)
model.std_errors           # np.ndarray | None — sandwich SE: sigma^2 * A @ X'X @ A'
model.intercept_std_error  # float | None
model.t_statistics         # np.ndarray | None — None when lambda_ > 0
model.p_values             # np.ndarray | None — None when lambda_ > 0
model.variance_factor()    # np.ndarray | None — the sandwich A @ X'X @ A' matrix
model.leverage_new(x_new)  # np.ndarray — see the shared note above
```

**`lambda_ > 0` inference rule:** `std_errors`/`intercept_std_error` are always the
ridge sandwich standard errors (matching R). `t_statistics`/`p_values` are `None`
when `lambda_ > 0` — a classical t-test on shrunken/biased coefficients is not
statistically valid. At `lambda_ = 0`, Ridge delegates fully to OLS inference
(`t_statistics`/`p_values` populated, matching OLS to machine precision).

**`conditioning_aware=(lambda_small, cond_threshold)`** picks λ from the design's
conditioning at fit time: `lambda_small` when the condition number `κ(XᵀX)` is at most
`cond_threshold`, the configured `lambda_` otherwise (useful when most groups are well
conditioned and only some need shrinkage). `effective_lambda` reports the choice;
`select_lambda(X)` returns it before fitting and `gram_condition_number(X)` is the
`κ(XᵀX)` it compares (`inf` for a rank-deficient design).

**`vcov()`** (0.11.0): coefficient covariance `σ̂² · M` with `M` the variance factor
(the ridge sandwich for `lambda_ > 0`), intercept first; its diagonal is the square of
`intercept_std_error` / `std_errors`, and at `lambda_ = 0` it equals R `vcov(lm)`.

**`lambda_scaling="glmnet"`** (0.11.0): minimises `||y − Xβ||² + n·λ·||β||²`, i.e.
`lambda_` on glmnet's scale (`glmnet(alpha = 0, standardize = FALSE)`); validated
against the closed form. The expressions `ps.ridge`, `ps.ridge_summary` and
`ps.ridge_predict` take the same `lambda_scaling` kwarg. **`solve_method`** selects the
linear solver as on `OLS` (and as on the `ps.ridge` expression).

**`loo(x, y)`** — exact leave-one-out quantities of the ridge fit at the same λ: the
ridge hat-matrix diagonal, `(yᵢ − ŷᵢ)/(1 − hᵢ)`, `ŷ₍ᵢ₎`, and PRESS / its RMSE /
predicted R². Equal to refitting without each row (checked in the test suite).

### `hc_inference` (Ridge)

Compute HC-robust (heteroscedasticity-consistent) standard errors and p-values for an
already-fitted Ridge model. Supports HC0–HC3 sandwich estimators.

```python
from polars_statistics import Ridge

model = Ridge(lambda_=1.0)
model.fit(X, y)
hc = model.hc_inference(X, y, hc_type="hc3")  # Returns dict with se, t_stat, p_value
```

**Supported `hc_type` values:** `"hc0"`, `"hc1"`, `"hc2"`, `"hc3"` (default `"hc3"`).

### `fit_from_accumulator` (Ridge)

Fit Ridge from precomputed sufficient statistics.

```python
model = Ridge(lambda_=1.0)
model.fit_from_accumulator(accumulator)  # accumulator: MomentAccumulator
```

---

## ElasticNet

Elastic Net regression (L1 + L2 regularization).

```python
from polars_statistics import ElasticNet

model = ElasticNet(
    lambda_: float = 1.0,
    alpha: float = 0.5,  # L1 ratio (0 = Ridge, 1 = Lasso)
    with_intercept: bool = True,
    max_iter: int = 1000,  # coordinate-descent iterations
    tol: float = 1e-4,
    lambda_scaling: str = "raw",   # 0.11.0: "raw" or "glmnet"
)
model.fit(X, y)

model.coefficients, model.intercept, model.r_squared
model.lambda_value, model.alpha_value   # the penalty settings used
model.n_nonzero                         # 0.11.0: number of non-zero slopes
```

**`lambda_scaling="glmnet"`** (0.11.0) solves glmnet's objective
`(1/2n)||y − Xβ||² + λ[(1−α)/2 ||β||² + α||β||₁]` directly, so `lambda_` / `alpha` are
glmnet's `lambda` / `alpha` (`glmnet(standardize = FALSE)`; validated to 1e-6, and
`n_nonzero` equals glmnet's `df`). The expressions `ps.elastic_net` / `ps.lasso` and
their `_summary` / `_predict` variants take `lambda_scaling`, `max_iter` and `tol`.

Since 0.10.0 (anofox-regression 0.12) the fit is the elastic-net solution by coordinate
descent; earlier releases returned a soft-thresholded ridge fit, so coefficients differ
for every fit with `alpha > 0` and `lambda_ > 0`. `ElasticNet` has no inference getters.

---

## WLS

Weighted Least Squares.

```python
from polars_statistics import WLS

model = WLS(
    with_intercept: bool = True,
    compute_inference: bool = True,
    alias_tolerance: float = 1e-7,
    solve_method: str | None = None,   # 0.11.0: "qr" (default), "svd", "cholesky"
)
model.fit(X, y, weights)  # weights: 1D numpy array

# Fit statistics (0.11.0; R summary(lm(weights = w)), logLik, AIC, BIC)
model.r_squared, model.adj_r_squared, model.mse, model.rmse
model.f_statistic, model.f_pvalue, model.aic, model.bic, model.log_likelihood
model.residuals, model.fitted_values          # np.ndarray (response residuals y − ŷ)
model.n_observations, model.n_parameters      # int
model.weights                                 # np.ndarray — the fit's observation weights

model.variance_factor()    # np.ndarray | None — inv(X'WX); see the OLS note above
model.leverage_new(x_new)  # np.ndarray — weighted hat-diagonal leverage; see the OLS note above

# Inference getters (populated when compute_inference=True)
model.std_errors, model.t_statistics, model.p_values      # np.ndarray | None — feature coefficients
model.conf_interval_lower, model.conf_interval_upper       # np.ndarray | None
model.intercept_std_error, model.intercept_t_statistic     # float | None
model.intercept_p_value, model.intercept_conf_interval      # float | None, tuple[float, float] | None

# Per-observation diagnostics
diag = model.augment(X, y, weights=None, residual_type=None)  # weights=None reuses the fit's own weights
```

**`alias_tolerance`** (default `1e-7`): same rank-deficiency tolerance as OLS — see
[Rank-deficient designs](#rank-deficient-designs-ols-wls) below.

**`.augment(x, y, weights=None, residual_type=None)`:** same R `broom::augment` semantics as
`OLS.augment` — see [`ps.augment`](../regression/diagnostics.md#augment-per-observation-diagnostics).
`weights=None` (default) reuses the fit's own weights rather than requiring them again.

> **Known limitation:** `WLS.hc_inference` raises `NotImplementedError` — HC-robust inference
> is not yet implemented for WLS. Use `OLS.hc_inference` or `Ridge.hc_inference` instead.

---

## RLS

Recursive Least Squares (online learning).

```python
from polars_statistics import RLS

model = RLS(
    forgetting_factor: float = 1.0,   # 1.0 = no forgetting
    with_intercept: bool = True,
    initial_p_diagonal: float = 1e6,
)
model.fit(X, y)

model.initial_p_diagonal_value  # float — the P0 = delta * I value used
model.p_matrix                  # 0.11.0: current P (inverse covariance), intercept first
model.update(x_row, y_new)      # 0.11.0: online update; returns the a-priori prediction
```

**`update(x, y)`** (0.11.0, anofox-regression `FittedRls::update`): feeds one new
observation (a 1-D feature row and a float), returns the prediction for `x` made before
the update, then updates the coefficients and `p_matrix`. With `forgetting_factor=1`
fitting the first rows and updating with the rest reproduces the batch fit. A row with
a non-finite value is skipped (state unchanged, returns NaN). `r_squared` and the other
fit statistics keep describing the batch passed to `fit`.

**`initial_p_diagonal`** (default `1e6`, matching the upstream crate's own default —
omitting it is identical to passing `1e6`): sets the diagonal value `delta` for the
initial covariance prior `P0 = delta * I`. A smaller value (e.g. `1e-3`) is a
"tighter" prior that measurably shifts early coefficient estimates toward zero
before enough observations have accumulated; a larger value is a "looser"
(less informative) prior. An invalid `delta` (negative or `NaN`) raises `ValueError`
at `.fit()` time (never a panic).

---

## BLS

Bounded Least Squares.

```python
from polars_statistics import BLS

model = BLS(
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    with_intercept: bool = True,
    lower_bounds: list[float] | None = None,   # 0.11.0: one per feature
    upper_bounds: list[float] | None = None,   # 0.11.0: one per feature
)
model.fit(X, y)
```

**`lower_bounds` / `upper_bounds`** (0.11.0): per-coefficient bounds (one entry per
feature column, `±inf` for unbounded; the intercept is never bounded). They override
the scalar `lower_bound` / `upper_bound`. Validated against R `bvls::bvls(bl=, bu=)`.

---

## Huber

Huber M-estimator (robust regression).

```python
from polars_statistics import Huber

model = Huber(
    epsilon: float = 1.35,
    alpha: float = 0.0001,
    with_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-5,
    compute_inference: bool = False,
    confidence_level: float = 0.95,
    scale: str = "mad",          # "mad" (MASS::rlm) or "joint" (sklearn HuberRegressor)
)
model.fit(X, y)

# Properties
model.coefficients      # np.ndarray
model.intercept         # float or None
model.scale             # float — robust scale estimate
model.epsilon           # float
model.outliers          # np.ndarray[bool] — down-weighted observations
model.n_outliers        # int
model.r_squared         # float
model.mse               # float
model.rmse              # float
model.n_observations    # int
model.weights           # 0.11.0: IRLS weights min(1, epsilon / |r / scale|) (MASS::rlm()$w)
model.converged, model.iterations   # 0.11.0: IRLS convergence

# Inference (only populated when compute_inference=True; all None otherwise)
model.std_errors               # np.ndarray | None
model.t_statistics              # np.ndarray | None
model.p_values                  # np.ndarray | None
model.conf_interval_lower       # np.ndarray | None
model.conf_interval_upper       # np.ndarray | None
model.intercept_std_error       # float | None
model.intercept_t_statistic     # float | None
model.intercept_p_value         # float | None
model.intercept_conf_interval   # tuple[float, float] | None
```

**`compute_inference=True`** validates against R `MASS::rlm(method = "XtX")`'s
covariance (the nine getters above). Default `False` keeps every getter `None`
(no inference computed, faster fit). `confidence_level` controls the width of
`conf_interval_lower`/`conf_interval_upper`/`intercept_conf_interval` — a narrower
`confidence_level` (e.g. `0.90`) gives a strictly narrower interval around the
same point estimate.

**`scale`** (default `"mad"`): `"mad"` re-estimates σ by the MAD of the residuals at
every IRLS step (`MASS::rlm`). `"joint"` minimises Owen's concomitant-scale objective
jointly in (β, σ), as scikit-learn's `HuberRegressor`; `scale`, `outliers` and `alpha`
then have sklearn's meaning (`scale_`, `outliers_`, `alpha`). Validated against
scikit-learn 1.9 (coefficients and scale to 5e-5; objective never worse). The
expression `ps.huber(..., scale="joint")` takes the same option.

---

## PLS

Partial Least Squares regression.

```python
from polars_statistics import PLS

model = PLS(
    n_components: int = 2,
    with_intercept: bool = True,
    tol: float = 1e-6,
    scale: bool = True,
)
model.fit(X, y)

# Methods
predictions = model.predict(X_new)
latent      = model.transform(X_new)   # Project into latent space

# Properties
model.coefficients              # np.ndarray
model.intercept                 # float or None
model.n_components              # int
model.explained_variance_ratio  # np.ndarray (one entry per component)
model.r_squared                 # float
model.n_observations            # int

# SIMPLS internals (0.11.0)
model.weights      # (p, k) — W with scores T = (X − x̄) W (R plsr(method="simpls")$projection)
model.x_loadings   # (p, k) — P ($loadings)
model.y_loadings   # (k,)   — Q ($Yloadings)
model.scores       # (n, k) — T ($scores)
model.x_means      # (p,)   — ($Xmeans)
model.y_mean       # float  — ($Ymeans)
```

The SIMPLS accessors match R `pls::plsr(method = "simpls", scale = FALSE)` up to the
sign of each component.

---

## Quantile

Quantile regression.

```python
from polars_statistics import Quantile

model = Quantile(
    tau: float = 0.5,  # Quantile to estimate
    with_intercept: bool = True,
    alpha: float = 0.0,  # L1 penalty on the slopes
    epsilon: float = 1e-6,  # 0.11.0: IRLS smoothing of the warm start
)
model.fit(X, y, weights=None)

# Additional properties
model.alpha            # float
model.tau              # float
model.pseudo_r_squared # float
model.check_loss       # float
model.converged, model.iterations   # 0.11.0: IRLS iterations before the simplex polish
```

**`alpha`** (default `0`): L1 penalty on the slopes (the intercept is unpenalized),
scikit-learn's `QuantileRegressor(alpha=...)` objective
`(1/Σw) Σ wᵢ ρ_τ(rᵢ) + alpha ‖β‖₁`, solved exactly as a linear program — penalized
slopes are exactly `0`. `alpha=0` is the unpenalized `quantreg::rq` fit. Optional
`weights` in `fit` are observation weights. Validated against scikit-learn 1.9 (1e-8).
The expression `ps.quantile(..., alpha=...)` takes the same option, and since 0.11.0
so do `ps.quantile_summary` and `ps.quantile_predict`. **`epsilon`** (0.11.0) smooths
the IRLS weights `1 / max(|r|, epsilon)` of the warm start; the simplex polish then
reaches the exact LP optimum, so it rarely changes the result.

### Inference, prediction intervals and the quantile process (0.11.0)

```python
m = Quantile(tau=0.5).fit(X, y)
inf = m.inference(X, y, se="nid", level=0.95)  # se: "nid" | "iid" | "boot"
# dict: estimate, std_error, statistic, p_value, conf_low, conf_high (intercept first),
#       covariance, df_residual, bandwidth, sparsity, n_boot, se, tau, level
p = m.predict_interval(X_new, level=0.95)     # dict: fit, se, lower, upper
proc = m.process(X, y, taus=[0.1, 0.25, 0.5, 0.75, 0.9], se="nid")
# dict: taus and len(taus) x k arrays estimate, std_error, ..., conf_high
Quantile.hall_sheather_bandwidth(tau=0.5, n=100)  # 0.2093... (quantreg bandwidth.rq)
```

`inference` reproduces `quantreg::summary.rq(se = ...)` (anofox-regression
`FittedQuantile::inference`): `"iid"` is `τ(1−τ) s² (XᵀX)⁻¹` with the sparsity `s` from the
ordered residuals, `"nid"` the Hendricks–Koenker sandwich with the Hall–Sheather bandwidth,
`"boot"` an `(x, y)`-pair bootstrap with `n_boot=200` resamples from `seed=0` (reproducible;
the draws differ from R's, so only the size of the SEs matches R). `statistic = estimate /
std_error`, p-values are two-sided from Student's t with `n − k` d.f. and the limits are
`estimate ± t · std_error`. Pass the data the model was fitted on; weighted or L1-penalized
(`alpha > 0`) fits raise `ValueError`. `predict_interval` uses the covariance of the last
`inference` call (`quantreg::predict.rq(interval = "confidence")`; there is no prediction
interval) and raises until `inference` has run. `process` refits at each `τ`
(`rq(y ~ x, tau = taus)`) with this model's `with_intercept`. Validated against quantreg 6.1
(`summary.rq`, `predict.rq`, `rq(tau = 1:9/10)`) at 1e-8. The expressions are
`ps.quantile_summary(se=)`, `ps.quantile_predict(interval="confidence")` and
`ps.quantile_process`.

---

## Isotonic

Isotonic (monotonic) regression.

```python
from polars_statistics import Isotonic

model = Isotonic(
    increasing: bool = True,
    tolerance: float = 1e-10,   # 0.11.0: x values closer than this are tied
)
model.fit(x, y, weights=None)  # x, y: 1D numpy arrays; 0.11.0: observation weights

# Properties
model.r_squared        # float
model.fitted_values    # np.ndarray
```

**`weights`** (0.11.0): weighted pool-adjacent-violators, validated against R
`Iso::pava(y, w)`; `fit_2d` takes the same keyword.

---

## MomentAccumulator

Online sufficient-statistic accumulator for OLS and Ridge. Accumulate batches of data
and pass to `fit_from_accumulator` to fit a model without materialising the full dataset.

```python
from polars_statistics import MomentAccumulator

acc = MomentAccumulator(n_features: int, with_intercept: bool = True)
acc.update(X_batch, y_batch)  # Call repeatedly with data batches
acc.update(X_batch2, y_batch2)

# Fit OLS or Ridge from accumulated statistics
from polars_statistics import OLS, Ridge
model = OLS().fit_from_accumulator(acc)
```

**Properties:**
```python
acc.n_samples    # int — total observations accumulated
acc.n_features   # int — number of features
```

**Example:**
```python
import numpy as np
from polars_statistics import MomentAccumulator, OLS

acc = MomentAccumulator(n_features=2)
for chunk in data_chunks:
    acc.update(chunk[:, :2], chunk[:, 2])

model = OLS().fit_from_accumulator(acc)
print(model.coefficients, model.r_squared)
```

---

## TheilSen

Theil-Sen median-of-slopes estimator — highly robust to outliers (up to ~29% contamination).

```python
from polars_statistics import TheilSen

model = TheilSen(
    with_intercept: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    univariate_pairwise: bool = True,
    compute_inference: bool = False,
    confidence_level: float = 0.95,
    ci_method: str = "auto",     # "auto", "exact" or "bootstrap"
    n_bootstrap: int = 999,
)
model.fit(X, y)

# Properties
model.coefficients      # np.ndarray
model.intercept         # float or None
model.r_squared         # float
model.n_observations    # int

# Intervals (compute_inference=True)
model.conf_interval_lower, model.conf_interval_upper   # np.ndarray | None
model.intercept_conf_interval                          # (lo, hi) | None — bootstrap only
model.std_errors, model.intercept_std_error            # bootstrap SDs | None
model.t_statistics, model.p_values                     # Kendall z / p | None — exact only
model.ci_method                                        # "exact" | "bootstrap" | None
model.bootstrap_replicates                             # int | None
model.converged, model.iterations                      # 0.11.0: spatial-median iteration
```

**Confidence intervals** (`compute_inference=True`): `ci_method="exact"` is Sen's (1968)
distribution-free interval for the single slope (one feature with an intercept), with
Kendall's tie-corrected z statistic and two-sided p-value — R `trend::sens.slope` /
`cor.test(method = "kendall")`, validated to 1e-12. `"bootstrap"` is a pairs bootstrap
(`n_bootstrap` refits) with percentile intervals and bootstrap SDs for every coefficient
and the intercept. `"auto"` uses the exact interval when it applies.

**`univariate_pairwise`** (default `True`): for a single-feature `X`, use the
classical Theil-Sen estimator — the median of all pairwise slopes (Sen, 1968).
Set `univariate_pairwise=False` to use sklearn's spatial-median-over-subsamples
estimator instead (the original behaviour for single-feature data; this is always
the estimator used for multi-feature `X` regardless of this flag).

**Rank-deficient design (anofox-regression 0.5.15 #50):** a column that is exactly
linearly dependent on another is aliased to `NaN` in `coefficients` (not a huge
near-`1e14` value) — the same aliasing convention used elsewhere in this library
for genuinely rank-deficient designs.

**Example:**
```python
import numpy as np
from polars_statistics import TheilSen

X = np.column_stack([np.linspace(0, 10, 50)])
y = 2.5 * X[:, 0] + 1.0 + np.random.normal(0, 0.5, 50)
y[0] = 100.0  # outlier

model = TheilSen()
model.fit(X, y)
print(model.coefficients)  # ~[2.5]
```

---

## RANSAC

Random Sample Consensus — fits a model to an inlier subset by iteratively sampling
random minimal subsets and identifying consensus inliers.

```python
from polars_statistics import RANSAC

model = RANSAC(
    min_samples: int | float | None = None,  # Fraction or count of min samples per trial
    residual_threshold: float | None = None, # Max residual to count as inlier
    max_trials: int = 100,
    stop_probability: float = 0.99,
    stop_n_inliers: int | None = None,
    random_state: int = 0,
    with_intercept: bool = True,
    compute_inference: bool = False,
    confidence_level: float = 0.95,
)
model.fit(X, y)

# Properties — describe the inlier-only fit (anofox-regression 0.5.14 #35)
model.coefficients      # np.ndarray (fitted on inlier set)
model.intercept         # float or None
model.inlier_mask       # np.ndarray[bool] — per-observation inlier flag
model.n_inliers         # int
model.r_squared         # float (on inlier set)
model.n_observations    # int — now reports n_inliers, not the full sample size

# Inference (only populated when compute_inference=True; same 9 getters as Huber)
model.std_errors               # np.ndarray | None
model.t_statistics              # np.ndarray | None
model.p_values                  # np.ndarray | None
model.conf_interval_lower       # np.ndarray | None
model.conf_interval_upper       # np.ndarray | None
model.intercept_std_error       # float | None
model.intercept_t_statistic     # float | None
model.intercept_p_value         # float | None
model.intercept_conf_interval   # tuple[float, float] | None

# Inlier-OLS fit statistics (now meaningful — computed on the inlier subset)
model.adj_r_squared     # float
model.mse               # float
model.rmse              # float
model.f_statistic       # float
model.f_pvalue          # float
model.aic               # float
model.bic               # float
model.log_likelihood    # float

model.inlier_fit()      # OLS — a real fitted OLS instance on just the inliers
```

**0.8.0 semantics (anofox-regression 0.5.14 #35):** `r_squared`, `n_observations`,
and every fit-stat getter above describe the **inlier-only OLS fit**
(`|residual| <= residual_threshold`), not the full sample — `n_observations` equals
`n_inliers`, not the original row count. `residuals` still covers every row (not
just inliers). A constant-response design (sklearn's MAD=0 semantics) fits cleanly.

**`inlier_fit()`** returns a real, independently usable `OLS` instance (via
`PyOLS::from_fitted`) fit on exactly the inlier rows — its `coefficients`,
`intercept`, and `std_errors` match RANSAC's own to `1e-12`. Use it when you want
the full `OLS` API (e.g. `.summary()`, `.leverage_new()`) on the inlier subset.

**Example:**
```python
from polars_statistics import RANSAC

model = RANSAC(residual_threshold=2.0, random_state=42, compute_inference=True)
model.fit(X, y)
print(f"Inliers: {model.n_inliers}/{len(y)}")   # n_observations == n_inliers
print(model.std_errors, model.p_values)

inlier_ols = model.inlier_fit()
print(inlier_ols.summary())
```

---

## BayesianRidge

Bayesian Ridge regression with automatic regularization via evidence maximisation.
Provides posterior mean coefficients and per-prediction uncertainty.

```python
from polars_statistics import BayesianRidge

model = BayesianRidge(
    fit_intercept: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    alpha_1: float = 1e-6,   # Prior on noise precision (Gamma shape)
    alpha_2: float = 1e-6,   # Prior on noise precision (Gamma rate)
    lambda_1: float = 1e-6,  # Prior on weight precision (Gamma shape)
    lambda_2: float = 1e-6,  # Prior on weight precision (Gamma rate)
    alpha_init: float | None = None,   # Starting noise precision
    lambda_init: float | None = None,  # Starting weight precision
)
model.fit(X, y)

# Properties
model.coefficients        # np.ndarray (posterior mean)
model.intercept           # float
model.alpha_              # float — estimated noise precision
model.lambda_             # float — estimated weight precision
model.sigma_diag          # np.ndarray — posterior variance of each weight
model.sigma               # 0.11.0: posterior covariance (p, p) (sklearn sigma_)
model.log_marginal_likelihood  # 0.11.0: evidence at the optimum (sklearn scores_[-1])
model.converged, model.iterations   # 0.11.0: evidence iterations (sklearn n_iter_)
model.residuals           # np.ndarray
model.r_squared           # float
model.n_observations      # int

# Posterior uncertainty
model.predict_std(X_new)              # predictive SD sqrt((x − x̄)ᵀΣ(x − x̄) + 1/α)
model.credible_intervals(level=0.95)  # dict: level, sd, lower, upper, intercept_sd,
                                      #       intercept_interval
```

`predict_std` is scikit-learn's `predict(X, return_std=True)` (≥ 1.9, centred rows);
`credible_intervals` gives the Gaussian-posterior SDs and central intervals of the
coefficients and the intercept. Both validated against scikit-learn 1.9 (1e-6). `ARD`
has the same two methods (pruned features get SD 0 and the interval `[0, 0]`).
`sigma`, `log_marginal_likelihood`, `kept_features` and the iteration counts (0.11.0)
match scikit-learn 1.9 (`sigma_`, `scores_[-1]`, `n_iter_`) to 1e-8.

---

## ARD

Automatic Relevance Determination (ARD) regression — sparse Bayesian model with per-feature
precision hyperparameters. Automatically prunes irrelevant features by driving their
precision to infinity.

```python
from polars_statistics import ARD

model = ARD(
    fit_intercept: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    threshold_lambda: float = 1e4,   # Features pruned when precision > threshold
)
model.fit(X, y)

# Properties
model.coefficients         # np.ndarray (posterior mean; pruned features are 0)
model.intercept            # float
model.alpha_               # float — estimated noise precision
model.lambdas              # np.ndarray — per-feature precision
model.kept_features        # 0.11.0: list[int] — features with λ_j < threshold_lambda
model.sigma                # 0.11.0: posterior covariance over the kept features (k, k)
model.sigma_diag           # 0.11.0: posterior variance per feature (0 when pruned)
model.converged, model.iterations   # 0.11.0
model.r_squared            # float
model.n_observations       # int
model.predict_std(X_new), model.credible_intervals(level=0.95)   # as BayesianRidge
```

---

## LARS

Least Angle Regression — efficiently computes the full piecewise-linear regularization
path from null model to OLS.

```python
from polars_statistics import LARS

model = LARS(
    method: str = "lar",                 # "lar" or "lasso" (LassoLars path)
    fit_intercept: bool = True,
    n_nonzero_coefs: int | None = None,  # Stop when this many features enter; None = full path
    alpha: float = 0.0,                  # LassoLars regularisation strength
    standardize: bool = False,
)
model.fit(X, y)

# Properties
model.coefficients         # np.ndarray (at stopping point)
model.intercept            # float
model.alphas               # np.ndarray — regularization values along the path
model.coefs_path           # 0.11.0: (n_steps, p) coefficient path, step 0 = zeros
model.active               # 0.11.0: list[int] — active predictors, in entry order
model.r_squared            # float
model.adj_r_squared        # float (0.8.0) — R convention, df = active coefficients + intercept
model.mse                  # float (0.8.0)
model.rmse                 # float (0.8.0)
model.model_info           # dict (0.8.0) — {"model_type": "lars", "family": "gaussian", "link": "identity"}
model.n_observations       # int
```

**`adj_r_squared`/`mse`/`rmse` (0.8.0, anofox-regression 0.5.21 #65):** use R's `summary(lm())`
convention, `df = active coefficients + intercept`. For the full LAR path this matches
`summary(lm())` exactly; for `n_nonzero_coefs` stopping early (the active-set df formula) or a
fit without an intercept, `rmse`/`adj_r_squared` match `OLS(add_intercept=False)` fit on the
same active features.

**`coefs_path` / `active`** (0.11.0): the path on the original predictor scale (R
`lars(..., normalize = FALSE)$beta`, sklearn `coef_path_.T`) and sklearn's `active_`
(a predictor LassoLars dropped and re-admitted appears at its re-entry position).
Validated against R `lars` 1.3 for `"lar"` and `"lasso"`; `alphas` equals
`lars(...)$lambda` followed by the final (≈ 0) step.

**Example:**
```python
from polars_statistics import LARS

model = LARS(n_nonzero_coefs=5)
model.fit(X, y)
print(f"Active features: {(model.coefficients != 0).sum()}")
```

**Collinear columns** (anofox-regression 0.5.19 #62): when two feature columns are
exactly collinear (e.g. `x2 = 2 * x1`), LARS aliases the *later* column — its
coefficient is `NaN` and the fit equals the reduced model without it — instead of a
platform-dependent result that could previously raise on one architecture and fit on
another.

---

## PassiveAggressive

Online Passive-Aggressive regression — updates only when the current prediction error
exceeds `epsilon` (PA) or combines hinge loss with L2 regularization (PA-I / PA-II).

```python
from polars_statistics import PassiveAggressive

model = PassiveAggressive(
    c: float = 1.0,                  # Aggressiveness (smaller = more regularization)
    epsilon: float = 0.1,            # Insensitive zone width
    with_intercept: bool = True,
    max_iter: int = 1000,
    tol: float = 1e-3,
    shuffle: bool = True,
    loss: str = "epsilon_insensitive",  # or "squared_epsilon_insensitive"
    random_state: int = 0,
)
model.fit(X, y)
model.partial_fit(x_row, y_value)   # online single-sample update

# Properties
model.coefficients         # np.ndarray
model.intercept            # float or None
model.n_iter               # int — actual iterations until convergence
model.r_squared            # float
model.n_observations       # int
```

**Example:**
```python
from polars_statistics import PassiveAggressive

# Online-style update for large datasets
model = PassiveAggressive(c=0.1, epsilon=0.05, loss="squared_epsilon_insensitive")
model.fit(X_train, y_train)
```

---

## Class Summary

| Class | Parameters |
|-------|------------|
| `OLS` | `with_intercept`, `compute_inference`, `alias_tolerance` |
| `Ridge` | `lambda_`, `with_intercept`, `compute_inference`, `confidence_level`, `conditioning_aware` |
| `ElasticNet` | `lambda_`, `alpha`, `with_intercept`, `max_iter`, `tol` |
| `WLS` | `with_intercept`, `compute_inference`, `alias_tolerance` |
| `RLS` | `forgetting_factor`, `with_intercept`, `initial_p_diagonal` |
| `BLS` | `lower_bound`, `upper_bound`, `with_intercept` |
| `Huber` | `epsilon`, `alpha`, `with_intercept`, `max_iter`, `tol`, `compute_inference`, `confidence_level`, `scale` |
| `PLS` | `n_components`, `with_intercept`, `tol`, `scale` |
| `Quantile` | `tau`, `with_intercept`, `max_iterations`, `tolerance`, `alpha` |
| `Isotonic` | `increasing` |
| `MomentAccumulator` | `n_features`, `with_intercept` |
| `TheilSen` | `with_intercept`, `max_subpopulation`, `n_subsamples`, `max_iter`, `tol`, `random_state`, `univariate_pairwise`, `compute_inference`, `confidence_level`, `ci_method`, `n_bootstrap` |
| `RANSAC` | `min_samples`, `residual_threshold`, `max_trials`, `stop_probability`, `stop_n_inliers`, `random_state`, `with_intercept`, `compute_inference`, `confidence_level` |
| `BayesianRidge` | `fit_intercept`, `max_iter`, `tol`, `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`, `alpha_init`, `lambda_init` |
| `ARD` | `fit_intercept`, `max_iter`, `tol`, `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`, `threshold_lambda` |
| `LARS` | `method`, `fit_intercept`, `n_nonzero_coefs`, `alpha`, `standardize` |
| `PassiveAggressive` | `c`, `epsilon`, `with_intercept`, `max_iter`, `tol`, `shuffle`, `loss`, `random_state` |

---

## See Also

- [GLM Model Classes](glm.md)
- [ALM Class](alm.md)
- [Test Model Classes](tests.md)
