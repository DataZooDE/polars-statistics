# Forecast Comparison Tests

Tests for comparing predictive accuracy of forecasting models. Essential for model selection and evaluation in time series analysis.

> **Validation:** All forecast comparison tests are validated against R implementations (forecast package, MCS package).

## `diebold_mariano`

Diebold-Mariano test for equal predictive accuracy between two forecasts.

The standard test for comparing out-of-sample forecast accuracy. Tests whether two forecasting models have equal expected loss.

```python
ps.diebold_mariano(
    errors1: Union[pl.Expr, str],
    errors2: Union[pl.Expr, str],
    loss: str = "squared",  # "squared", "absolute"
    horizon: int = 1,       # Forecast horizon
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Null hypothesis:** The two forecasts have equal expected loss (E[d_t] = 0 where d_t = L(e1_t) - L(e2_t)).

**Parameters:**
- `loss="squared"`: Mean squared error (MSE) - penalizes large errors more
- `loss="absolute"`: Mean absolute error (MAE) - more robust to outliers
- `horizon`: Forecast horizon h; accounts for autocorrelation in h-step ahead forecast errors

**When to use:**
- Comparing two competing forecasting models
- Model selection for time series prediction
- Evaluating whether a complex model beats a simple benchmark

**Example:**
```python
# Compare ARIMA vs neural network forecasts
df.select(ps.diebold_mariano("arima_errors", "nn_errors", horizon=1))

# Multi-step ahead comparison with MAE loss
df.select(ps.diebold_mariano("model1_errors", "model2_errors",
                              loss="absolute", horizon=4))
```

**Reference:** Diebold, F.X. & Mariano, R.S. (1995). "Comparing Predictive Accuracy", Journal of Business & Economic Statistics.

---

## `permutation_t_test`

Permutation-based t-test for comparing two samples (non-parametric).

Uses permutation resampling to compute exact p-values without distributional assumptions. Valid for any sample size.

```python
ps.permutation_t_test(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Null hypothesis:** The two samples come from the same distribution.

**When to use:**
- Small samples where t-test assumptions may not hold
- Non-normal data
- When exact p-values are required

---

## `clark_west`

Clark-West test for comparing nested forecasting models.

Adjusts the Diebold-Mariano test for the case when one model nests another (e.g., comparing AR(1) vs AR(1) + X). The standard DM test is undersized for nested models.

```python
ps.clark_west(
    restricted_errors: Union[pl.Expr, str],
    unrestricted_errors: Union[pl.Expr, str],
    horizon: int = 1,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, p_value_two_sided: Float64}`

- `statistic`: the MSPE-adjusted t-ratio (HAC variance with `horizon - 1` lags)
- `p_value`: one-sided normal p-value `P(Z > statistic)`; small values favour the
  unrestricted model. This is the test Clark & West (2007) recommend.
- `p_value_two_sided` (new in 0.11.0): `2 * P(Z > |statistic|)`

Invalid input (fewer than 3 observations, unequal lengths, non-finite errors) gives `NaN` in
every field.

**Validation:** all three fields match the upstream R reference (`R/generate_refs.R`,
`horizon` 1 and 3) to 1e-10.

**Null hypothesis:** The restricted (simpler) model forecasts as well as the unrestricted model.

**When to use:**
- Comparing a benchmark model to an augmented version
- Testing if additional predictors improve forecasts
- Nested model comparison (e.g., random walk vs model with fundamentals)

**Reference:** Clark, T.E. & West, K.D. (2007). "Approximately Normal Tests for Equal Predictive Accuracy in Nested Models", Journal of Econometrics.

---

## `spa_test`

Superior Predictive Ability (SPA) test by Hansen (2005).

Tests whether any model in a set significantly outperforms a benchmark, controlling for data-snooping bias when many models are compared.

```python
ps.spa_test(
    benchmark: Union[pl.Expr, str],     # benchmark losses
    *models: Union[pl.Expr, str],       # one loss column per model
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value_consistent: Float64, p_value_upper: Float64, best_model_idx: UInt32, p_value_lower: Float64}`

- `statistic`: Hansen's studentized statistic `max_k(max(√n · d̄_k / ω̂_k, 0))`
- `p_value_consistent`: Hansen's consistent p-value (SPA_c), the one to report
- `p_value_upper`: the conservative upper bound (SPA_u, ≥ `p_value_consistent`)
- `best_model_idx`: index of the model with the largest mean loss improvement
- `p_value_lower`: Hansen's liberal lower bound (SPA_l, ≤ `p_value_consistent`); appended as
  the last field in 0.10.0

Invalid inputs (`n_bootstrap=0`, fewer than 2 observations, non-positive `block_length`)
give NaN.

!!! note "Changed in 0.10.0"
    The statistic is now studentized (previously about √n larger), and the
    consistent and upper p-values were swapped in earlier releases. `p_value_lower` is new.
    All three p-values are validated against a base-R implementation of Hansen (2005)
    (Monte-Carlo tolerance 0.025 with B = 20000).

**Null hypothesis:** No model outperforms the benchmark (max expected loss difference ≤ 0).

**Parameters:**
- `block_length`: Block length for stationary bootstrap; accounts for serial correlation

**When to use:**
- Comparing many models to a single benchmark
- Addressing data-snooping concerns in model selection
- Robust model comparison with multiple alternatives

**Reference:** Hansen, P.R. (2005). "A Test for Superior Predictive Ability", Journal of Business & Economic Statistics.

---

## `model_confidence_set`

Model Confidence Set (MCS) for identifying the set of best-performing models.

Returns a set of models that contains the best model(s) with a given confidence level. Unlike pairwise tests, MCS considers all models simultaneously.

```python
ps.model_confidence_set(
    *models: Union[pl.Expr, str],       # one loss column per model
    alpha: float = 0.1,
    statistic: str = "range",  # "range" (T_R) or "max" (T_max)
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
    bootstrap_method: str = "stationary",  # "stationary", "moving_block", "circular", "iid"
) -> pl.Expr
```

**Returns:** `Struct{included_models: List[UInt32], mcs_p_value: Float64, mcs_p_values: List[Float64], elimination_order: List[UInt32], eliminated_models: List[UInt32], step_p_values: List[Float64]}`

**Interpretation:**
- `included_models`: indices of the models in the confidence set (none rejected as worse than the best)
- `mcs_p_value`: the MCS p-value of the elimination step that stopped the procedure
- `mcs_p_values` (new in 0.10.0): the MCS p-value of every model, indexed by model position
  (R's `MCS p-Value` column; the best model has 1). Model `i` is in the set iff
  `mcs_p_values[i] >= alpha`.
- `elimination_order` (new in 0.10.0): model indices from the first eliminated (worst) to the
  best, R's `elimination.order`
- `eliminated_models` (new in 0.11.0): indices of the models removed from the set, in
  elimination order; always the first `len(eliminated_models)` entries of `elimination_order`
- `step_p_values` (new in 0.11.0): the raw p-value of each tested elimination step, before the
  running maximum (column 2 of R's `MCSprocedure` table, by step). Entry `k` belongs to
  `elimination_order[k]`. The procedure stops at the first step whose MCS p-value is at least
  `alpha`, so the list holds the eliminated models plus that last tested step (at most `m - 1`
  entries for `m` models, empty for one model). For the steps listed,
  `mcs_p_values[elimination_order[k]] == max(step_p_values[:k + 1])`.

!!! note "Changed in 0.10.0"
    Follows Hansen, Lunde & Nason (2011) as R `MCS::MCSprocedure`: one set of bootstrap
    indices for all steps, running-maximum MCS p-values, no `(c+1)/(B+1)` correction.
    Results can differ from earlier releases.

**Parameters:**
- `alpha=0.1`: Significance level for model elimination
- `statistic="range"`: elimination statistic, `"range"` (T_R) or `"max"` (T_max)
- `bootstrap_method="stationary"` (new in 0.10.0): resampling scheme of the shared bootstrap
  indices. `"moving_block"` with an integer `block_length=k` is R's
  `MCS::MCSprocedure(k = k)` (`k = 1`: IID); `"circular"` needs an integer `block_length`;
  `"iid"` ignores it. The default (stationary bootstrap with expected block length
  `block_length`) reproduces earlier releases.

**Validation:** `bootstrap_method="moving_block"` matches R `MCS::MCSprocedure` (T_max and
T_R, k = 1 and 3): identical elimination order and set, MCS p-values and step p-values
within 0.025 (B = 20000 on both sides).

```python
# Reproduce R: MCSprocedure(Loss, alpha = 0.1, B = 5000, statistic = "Tmax", k = 3)
df.select(
    ps.model_confidence_set(
        "m0", "m1", "m2", "m3", statistic="max", n_bootstrap=5000,
        bootstrap_method="moving_block", block_length=3, seed=1,
    ).alias("mcs")
).unnest("mcs")
```

**When to use:**
- Identifying all models that are statistically indistinguishable from the best
- Model selection when multiple good models exist
- Reporting uncertainty in model rankings

**Reference:** Hansen, P.R., Lunde, A. & Nason, J.M. (2011). "The Model Confidence Set", Econometrica.

---

## `mspe_adjusted`

MSPE-Adjusted SPA test for comparing nested models.

Combines the Clark-West adjustment for nested models with the SPA framework for multiple comparisons.

```python
ps.mspe_adjusted(
    benchmark: Union[pl.Expr, str],     # benchmark forecast errors
    *models: Union[pl.Expr, str],       # errors of the competing models
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value_consistent: Float64, p_value_upper: Float64, best_model_idx: UInt32, p_value_lower: Float64}` (same fields and 0.10.0 changes as [`spa_test`](#spa_test))

**When to use:**
- Multiple nested model comparisons
- Testing if any of several augmented models beats a simple benchmark

---

## Modern Distribution Tests

### `energy_distance`

Energy Distance test for comparing two distributions.

A powerful non-parametric test that detects differences in any moment of the distributions (mean, variance, shape). Based on the concept of statistical energy from physics.

```python
ps.energy_distance(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Null hypothesis:** The two samples come from the same distribution.

**Advantages:**
- Detects differences in location AND scale AND shape
- No parametric assumptions
- Works well in high dimensions

**When to use:**
- Testing if forecast error distributions differ between models
- Detecting distribution shift (covariate shift)
- General two-sample comparison

**Reference:** Székely, G.J. & Rizzo, M.L. (2013). "Energy Statistics", Wiley StatsRef.

---

### `energy_distance_nd`

Multivariate energy distance for comparing two multivariate samples.

Extends `energy_distance` to arbitrary dimension — accepts multiple feature columns and
computes the energy distance between the two multivariate distributions. Particularly
useful for comparing joint distributions of forecast error vectors or multivariate
covariate shifts.

```python
ps.energy_distance_nd(
    x_cols: list[Union[pl.Expr, str]],  # feature columns of sample X (one per dimension)
    y_cols: list[Union[pl.Expr, str]],  # feature columns of sample Y, same length
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Null hypothesis:** The two multivariate samples come from the same joint distribution.

**Difference from `energy_distance`:**
- `energy_distance`: univariate (single pair of columns)
- `energy_distance_nd`: multivariate (multiple feature columns per sample)

**When to use:**
- Comparing joint distributions of multivariate forecasts
- Detecting multivariate distribution shift
- Validating that two groups have the same multivariate covariate distribution

**Example:**
```python
import polars as pl
import polars_statistics as ps

# Two samples with 2 features each
df = pl.DataFrame({
    "x1_a": [1.0, 2.0, 3.0, 4.0, 5.0],
    "x2_a": [0.5, 1.5, 2.5, 3.5, 4.5],
    "x1_b": [1.5, 2.5, 3.5, 4.5, 5.5],
    "x2_b": [1.0, 2.0, 3.0, 4.0, 5.0],
})

result = df.select(
    ps.energy_distance_nd(["x1_a", "x2_a"], ["x1_b", "x2_b"], seed=42).alias("ed_nd")
)
```

---

### `mmd_test`

Maximum Mean Discrepancy (MMD) two-sample test with a Gaussian, Laplacian, linear or
polynomial kernel.

A kernel-based two-sample test that embeds distributions into a reproducing kernel Hilbert space. Widely used in machine learning for distribution comparison.

```python
ps.mmd_test(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    n_permutations: int = 999,
    seed: int | None = None,
    bandwidth: float | str = "median",  # "median" heuristic or a fixed bandwidth
    kernel: str = "gaussian",           # "gaussian", "laplacian", "linear", "polynomial"
    degree: int = 2,                    # polynomial kernel only
    scale: float = 1.0,                 # polynomial kernel only
    offset: float = 1.0,                # polynomial kernel only
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, bandwidth: Float64}`

- `statistic`: the unbiased MMD² with the chosen kernel
- `p_value`: permutation p-value `(c + 1) / (B + 1)`
- `bandwidth` (new in 0.10.0): the bandwidth `h` actually used (NaN for the linear and
  polynomial kernels)

**Kernels (new in 0.11.0):**

| `kernel` | k(a, b) | Uses |
|---|---|---|
| `"gaussian"` (default) | `exp(-(a - b)² / (2 h²))` | `bandwidth` |
| `"laplacian"` | `exp(-\|a - b\| / h)` | `bandwidth` |
| `"linear"` | `a · b` | — (compares means only) |
| `"polynomial"` | `(scale · a · b + offset)^degree` | `degree`, `scale`, `offset` |

The default keeps the behaviour of earlier releases exactly.

**Bandwidth (new in 0.10.0):** `bandwidth="median"` (the default) is the median
heuristic: the median absolute pairwise difference of the pooled sample, floored at 0.01 —
R `max(median(dist(c(x, y))), 0.01)`, matched to 1e-12. It applies to the Gaussian and
Laplacian kernels. A positive float fixes `h`.

```python
df.select(ps.mmd_test("x", "y", seed=1).alias("r")).unnest("r")
df.select(ps.mmd_test("x", "y", bandwidth=0.5, seed=1).alias("r")).unnest("r")
df.select(ps.mmd_test("x", "y", kernel="laplacian", seed=1).alias("r")).unnest("r")
df.select(
    ps.mmd_test("x", "y", kernel="polynomial", degree=3, scale=0.5, offset=2.0, seed=1)
    .alias("r")
).unnest("r")
```

**Validation:** the MMD² of every kernel matches the unbiased estimator computed in R to
1e-10 (`tests/fixtures/stats_gaps_v011_categorical_modern_reference.R`).

**Null hypothesis:** The two samples come from the same distribution.

**Advantages:**
- Powerful against a wide range of alternatives
- Detects subtle distributional differences
- Foundation of many generative model evaluations (GANs)

**When to use:**
- High-dimensional distribution comparison
- Detecting subtle differences in prediction distributions
- Model validation in machine learning

**Reference:** Gretton, A. et al. (2012). "A Kernel Two-Sample Test", JMLR.

---

### `mmd_test_nd`

*New in 0.11.0.* Multivariate MMD test: `mmd_test` on d-dimensional observations, one row
across d feature columns per observation (as `energy_distance_nd`).

```python
ps.mmd_test_nd(
    x_cols: list[Union[pl.Expr, str]],  # feature columns of sample X (one per dimension)
    y_cols: list[Union[pl.Expr, str]],  # feature columns of sample Y, same length
    n_permutations: int = 999,
    seed: int | None = None,
    bandwidth: float | str = "median",
    kernel: str = "gaussian",           # "gaussian", "laplacian", "linear", "polynomial"
    degree: int = 2,
    scale: float = 1.0,
    offset: float = 1.0,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, bandwidth: Float64}` (as `mmd_test`).

On rows `a`, `b` the kernels are `exp(-‖a - b‖² / (2 h²))` (Gaussian, euclidean distance),
`exp(-‖a - b‖₁ / h)` (Laplacian, L1 distance), `a · b` (linear) and
`(scale · a · b + offset)^degree` (polynomial). `bandwidth="median"` is the median euclidean
distance between all pairs of pooled rows, floored at 0.01 — R
`max(median(dist(rbind(X, Y))), 0.01)`; this bandwidth and the MMD² match the upstream R
reference (`pca_mmd_reference.csv`) to 1e-12 / 1e-10.

Rows with a null or non-finite value in any column of a sample are dropped from that sample.
The two samples can have different lengths (pad the shorter with nulls).

```python
df.select(
    ps.mmd_test_nd(["x1", "x2", "x3"], ["y1", "y2", "y3"], seed=42).alias("r")
).unnest("r")
```

---

### `wasserstein_distance`

*New in 0.11.0.* The p-Wasserstein (earth mover's) distance between the empirical
distributions of two samples,
`W_p = (∫₀¹ |F⁻¹(u) − G⁻¹(u)|^p du)^(1/p)`.

```python
ps.wasserstein_distance(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    p: float = 1.0,  # order, p >= 1
) -> pl.Expr
```

**Returns:** `Struct{distance: Float64}` (NaN for an empty sample or a NaN / infinite value).

Matches R `transport::wasserstein1d(x, y, p = p)` to 1e-12 (and, for `p=1`,
`scipy.stats.wasserstein_distance`). Nulls are dropped, so samples of different lengths can be
null-padded columns of one frame.

---

### `wasserstein_test`

*New in 0.11.0.* Permutation test on the p-Wasserstein distance, with evidently's
normalised drift score.

```python
ps.wasserstein_test(
    x: Union[pl.Expr, str],  # reference sample
    y: Union[pl.Expr, str],  # current sample
    p: float = 1.0,
    n_permutations: int = 999,  # 0 skips the test (p_value NaN)
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{distance: Float64, distance_normed: Float64, p_value: Float64}`

- `distance`: `W_p`, as `wasserstein_distance`
- `distance_normed`: `W_p / max(sd(x), 0.001)` with the population SD of the reference
  sample `x` (evidently's normed Wasserstein drift score)
- `p_value`: `(1 + #{W_p* ≥ W_p}) / (1 + n_permutations)` over random relabellings of the
  pooled sample

**Validation:** `distance` and `distance_normed` match the upstream R reference
(`transport::wasserstein1d`, `drift_reference.csv`) to 1e-12; the seeded p-value is within
Monte Carlo error of `twosamples::wass_test` (p = 1) and of 20000 R permutations (p = 2).

```python
df.select(ps.wasserstein_test("reference", "current", seed=1).alias("r")).unnest("r")
```

---

## Choosing a Test

| Situation | Recommended Test |
|-----------|-----------------|
| Two non-nested forecasting models | `diebold_mariano` |
| Nested models (restricted vs unrestricted) | `clark_west` |
| Many models vs one benchmark | `spa_test` |
| Find all "best" models | `model_confidence_set` |
| Many nested models | `mspe_adjusted` |
| General distribution comparison | `energy_distance` or `mmd_test` |
| Multivariate distribution comparison | `energy_distance_nd` or `mmd_test_nd` |
| Distance between two distributions (drift score) | `wasserstein_distance` / `wasserstein_test` |
| Non-parametric mean comparison | `permutation_t_test` |

---

## See Also

- [Parametric Tests](parametric.md) - Standard hypothesis tests
- [Non-Parametric Tests](nonparametric.md) - Distribution-free alternatives
- [Time-Series Diagnostics](timeseries.md) - ACF / PACF, Ljung-Box, Durbin-Watson
