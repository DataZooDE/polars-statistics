---
name: polars-statistics-getting-started
description: Get started with polars-statistics — install the package, understand the two API styles (expressions vs. PyModel classes), choose the right model with the decision matrix, and migrate from sklearn.
version: "0.15.0"
user-invocable: false
---

## Overview

`polars-statistics` is a Rust-backed statistical library for Python that exposes hypothesis
tests, ANOVA, regression, and related methods as native Polars expressions *and* as
sklearn-style PyModel classes. Every operation is validated against R.

**Two orthogonal API styles:**

- **Expression API** — integrate with `df.select(...)`, `df.group_by(...).agg(...)`, and
  `.over()` for lazy, per-group statistics inside a DataFrame pipeline.
- **PyModel API** — imperative `Model().fit(X, y)` classes for fine-grained inspection,
  prediction, and sklearn-style workflows.

Both styles share the same underlying Rust engine. Choose based on where the computation
lives in your workflow.

---

## When to use this skill

Route here when the user asks about:
- Installing `polars-statistics`
- Which import alias to use (`import polars_statistics as ps`)
- How the expression API differs from the PyModel API
- Which model or test to pick for a given task
- Migrating code from sklearn to polars-statistics
- General orientation before diving into a specific family

For deeper coverage of specific capability families, see **See also** at the bottom.

---

## API Reference

### Install

```bash
pip install polars-statistics
```

**Requirements:**
- Python 3.9+ (CPython; all platforms)
- Wheels available for: Linux x86\_64/aarch64, macOS x86\_64/ARM64, Windows x86\_64
- `polars>=1.10,<3` is a required dependency (installed automatically; since 0.10.0 —
  older 1.x releases lack `Expr.struct.unnest()`)

**Idiomatic imports:**

```python
import polars_statistics as ps   # conventional alias used in all examples
import polars as pl
```

**Version check:**

```python
print(ps.__version__)  # "0.15.0"
```

### Version notes (0.15.0)

- **rms toolkit, phase 2** (see `polars-statistics-regression`, Group 11): `wald_anova`,
  `fastbw`, `rms_summary`, `rms_contrast`, `rms_predict`, `rms_nomogram`, `rms_penalized`,
  `pentrace`, `rms_validate`, `rms_calibrate`, `rms_calibrate_cph`, `rms_bootcov`, plus
  formula terms `rcs(x, 4) * z`, `%ia%`, `cat(g, c(...))` and `Terms.with_knots`.
- **Behaviour change:** a repeated formula term (`a * b + a`) is kept once, as in R.

### Version notes (0.14.0)

- **Additive release:** no existing function, class, default or output field changed.
  0.12.0 and 0.13.0 were not published; their work ships in 0.14.0.
- **New model evaluation** (21 expressions): binary scores `auc` (with Dxy and the exact
  random-classifier `p_value`; weighted = `Hmisc::somers2`), `brier_score`, `log_loss`;
  curves `roc_curve`, `pr_curve`, `calibration_curve` (parallel list fields);
  `auc_null_quantile` / `auc_null_p_value`; metric suites `confusion_matrix`,
  `classification_metrics(average=)`, `regression_metrics`, `ndcg_at_k`,
  `ranking_metrics`; Harrell's indexes `concordance`, `rcorr_cens`, `lrm_stats`,
  `val_prob`, `gini_md`, `effective_sample_size`, `r2_measures`, `nagelkerke_r2`. Binary
  labels are boolean or 0 / 1, otherwise pass `pos_label=`. No partial AUC. See
  `polars-statistics-hypothesis-tests`.
- **New model families:** ordinal regression `Ordinal` / `ps.ordinal*` (`rms::orm`,
  `MASS::polr`), `ContinuationRatio` / `ps.continuation_ratio*`, `MultinomialLogistic` /
  `ps.multinomial_logistic*`, generalized least squares `GLS` / `ps.gls*` (`nlme::gls`)
  and causal mediation `Mediation` / `ps.mediate*` (`mediation::mediate`). String
  outcomes are coded in sorted order, `pl.Enum` outcomes in category order. See
  `polars-statistics-regression`.
- **New data drift:** `psi`, `kl_divergence`, `jensen_shannon`, `hellinger`, category
  drift tests (`tvd_test`, `drift_z_test`, `chisq_drift`, `g_drift`), evidently's
  `column_drift` / `dataset_drift` and the `drift_report` helper. Each takes two columns
  or one long column with `is_reference=`. See `polars-statistics-hypothesis-tests`.
- **New model monitoring:** fitted references `IsotonicCalibrator`, `PlattCalibrator`,
  `PCA`, `ReconstructionDrift`, `CBPE` (with `to_dict` / `from_dict`), passed to the
  expressions through `model=`; `threshold_band` / `threshold_alert`; embedding drift. See
  `polars-statistics-hypothesis-tests`.
- **New splines and transformations:** `rcs`, `lsp`, `bspline` and their knot helpers;
  formula terms `rcs()`, `lsp()`, `bs()`; `ps.terms` for per-term tests; `box_cox`,
  `smearing_estimate`, `areg` / `Areg`. See `polars-statistics-regression`.

### Version notes (0.11.0)

- **Additive outputs:** many test structs gained trailing fields (t-test / Yuen /
  Brunner-Munzel intervals and `df`, ANOVA group / cell / marginal means, TOST one-sided
  tests, chi-square `expected` / `residuals`, `model_confidence_set` elimination steps, and
  more). No field was renamed or reordered — read fields by name; see
  `polars-statistics-results`.
- **Behaviour change:** in `cohen_kappa`, `cramers_v`, `phi_coefficient` and
  `contingency_coef`, `statistic` is now the z statistic (NaN for the last three) and the
  standard error moved to the new `se` field. The kappa SE is upstream's approximation and
  differs from R `psych::cohen.kappa`; see `polars-statistics-hypothesis-tests`.
- **New statistics:** `kaplan_meier`, `log_rank`, `wasserstein_distance`,
  `wasserstein_test`, `mmd_test_nd` and `mmd_test(kernel=)`; `sample_indices` on the
  block-bootstrap classes.
- **New survival models:** `CoxPH` and the `coxph`, `coxph_summary`, `coxph_predict` and
  `cox_zph` expressions; AFT survival curves and quantiles
  (`aft_predict_survival_curve`, `aft_predict_quantiles`) and cluster-robust AFT SEs.
- **New regression options:** `na_action=` on OLS / WLS / Ridge / ElasticNet and the
  classic GLMs; GLM `cluster_vcov`, `lr_test`, `score_test`, `profile_confint`,
  `wald_test` (and `ps.lr_test`, `ps.glm_score_test`, `ps.profile_confint`,
  `ps.wald_test`); quantile-regression inference (`Quantile.inference`,
  `ps.quantile_summary(se=)`, `ps.quantile_process`); `ps.gamma*`;
  `ps.variance_decomposition`; `GLMM(n_agq=)`. See `polars-statistics-regression`.

### Version notes (0.10.0)

- **Python:** supported `polars` is `>=1.10,<3` (was `>=1.0.0`, never tested below 1.10).
- **Build stack:** compiled against Rust polars 0.55, pyo3-polars 0.28, pyo3 0.29, numpy 0.29.
  Rust users of the rlib need `polars = "0.55"` and a toolchain of at least
  `rust-version = "1.87"`.
- **Engines:** `anofox-statistics` 0.10.1 and `anofox-regression` 0.12.2. Several outputs
  changed to match R more closely (`spa_test`/`mspe_adjusted` statistic and swapped
  p-values, `model_confidence_set`, `pairwise_t_test` intervals, `icc` ICC(2,·) CIs,
  repeated-measures Huynh-Feldt, `ElasticNet` coefficients, Poisson SEs, GLM tolerance
  `1e-8`, `PSpline`, `ALM`, and more). See CHANGELOG.md, section "Behaviour changes", and the
  `polars-statistics-regression` / `polars-statistics-hypothesis-tests` skills before
  comparing numbers with an older release.
- **New surface:** `ps.ttest_1samp`, two-sample distribution tests (`ks_test_2sample`,
  `cvm_test_2sample`, `ad_test_ksamp`, `epps_singleton_test`), time-series diagnostics
  (`acf`, `pacf`, `ljung_box`, `box_pierce`, `durbin_watson_test`), model comparison
  (`nested_f_test`, `anova_table`), heteroskedasticity tests (`breusch_pagan`,
  `white_test`), `detect_separation`, `predict_se` on PyModels, and `se=True` on the
  `*_predict` expressions. Existing output structs gained trailing fields; see
  `polars-statistics-results`.
- **NaN rows:** a PyModel `fit` now drops rows whose `X` or `y` contain NaN (R `na.omit`):
  `n_observations`, `residuals`, and `fitted_values` cover complete cases only, and `predict`
  returns NaN for NaN rows. Infinite values still raise. Expressions are unchanged and follow
  `null_policy`.

---

### Two API Styles

#### Expression API

Best for: group-level statistics inside a DataFrame pipeline, lazy evaluation, `.over()`,
`group_by(...).agg(...)`.

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(0)
df = pl.DataFrame({
    "group": ["A"] * 30 + ["B"] * 30,
    "y":  rng.normal(1.0, 0.5, 60).tolist(),
    "x1": rng.normal(2.0, 0.3, 60).tolist(),
    "x2": rng.normal(0.5, 0.2, 60).tolist(),
})

# Whole-frame test (no group_by)
df.select(ps.ttest_ind("y", "x1"))

# Per-group test
df.group_by("group").agg(
    ps.ttest_ind("y", "x1").alias("t")
)

# Per-row predictions with .over() — window function style
df.with_columns(
    ps.ols_predict("y", "x1", "x2").over("group").alias("pred")
)
```

Expression results are **Polars Struct columns**. Unpack them with:

```python
import polars as pl
import polars_statistics as ps

df_ab = pl.DataFrame({
    "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "b": [2.0, 2.5, 3.5, 4.5, 5.5, 7.0],
})

# Access one field
df_ab.select(ps.ttest_ind("a", "b").alias("t"))["t"].struct.field("p_value")

# Unnest all fields using the results helper
result = df_ab.select(ps.ttest_ind("a", "b").alias("t"))
ps.unnest(result, "t")   # columns: statistic, p_value, df, mean_x, mean_y, ci_lower, ci_upper
```

#### PyModel API

Best for: imperative sklearn-style workflows, fine-grained inspection, prediction,
streaming, cross-validation, and anything operating on NumPy arrays.

```python
from polars_statistics import OLS
import polars as pl
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "x1": rng.normal(0, 1, 80).tolist(),
    "x2": rng.normal(0, 1, 80).tolist(),
})
# y = 1.5*x1 - 0.8*x2 + noise (simulates data.csv)
y_arr = df["x1"].to_numpy() * 1.5 - df["x2"].to_numpy() * 0.8 + rng.normal(0, 0.3, 80)
df = df.with_columns(pl.Series("y", y_arr))

X = df.select("x1", "x2").to_numpy()   # shape (n, p), float64
y = df["y"].to_numpy()                  # shape (n,)

m = OLS(add_intercept=True).fit(X, y)
print(m.r_squared)
print(m.coefficients)
print(m.summary())

yhat = m.predict(X)        # numpy array
score = m.score(X, y)      # R²
```

Every PyModel class shares this interface:
- `__init__(...)` — set hyperparameters
- `.fit(X, y)` → returns self (chainable); `X` is `(n, p)` float64 array, `y` is `(n,)`
- `.predict(X)` → `numpy.ndarray`
- `.score(X, y)` → `float` (R²)
- `.is_fitted()` → `bool` — always check before accessing fitted properties
- `.summary()` → `str` — human-readable coefficient table
- `.to_dict()` → `dict` — machine-readable result map

---

### Model Selection Matrix

| Task | Expression API | PyModel API | Notes |
|------|---------------|-------------|-------|
| Compare two group means | `ps.ttest_ind("a","b")` | `TTestInd` | `equal_var=False` (Welch's) by default |
| Paired samples | `ps.ttest_paired("x","y")` | `TTestPaired` | — |
| Non-parametric two groups | `ps.mann_whitney_u("a","b")` | `MannWhitneyU` | continuity correction on by default |
| Multiple groups (parametric) | `ps.one_way_anova("g1","g2","g3")` | — | wide format: one column per group |
| Multiple groups (non-parametric) | `ps.kruskal_wallis("g1","g2","g3")` | `KruskalWallis` | same wide-format requirement |
| Two-factor design | `ps.two_way_anova("y","fac_a","fac_b")` | — | auto-encodes string factors |
| Repeated measures | `ps.repeated_measures_anova("val","subj","cond")` | — | balanced design required |
| Normality check (n < 5000) | `ps.shapiro_wilk("x")` | `ShapiroWilk` | — |
| Normality check (n >= 20) | `ps.dagostino("x")` | `DAgostino` | — |
| Pearson/Spearman correlation | `ps.pearson("x","y")` / `ps.spearman("x","y")` | — | returns estimate + CI |
| Non-linear association | `ps.distance_cor("x","y")` | — | detects non-linear dependence |
| Equivalence testing | `ps.tost_t_test_two_sample("x","y")` | — | replaces significance-only testing |
| Distribution comparison | `ps.mmd_test("x","y")` / `ps.energy_distance("x","y")` | — | detects location + scale + shape shifts |
| Linear regression (pipeline) | `ps.ols("y","x1","x2")` | — | expression form for group_by |
| Linear regression (imperative) | — | `OLS(add_intercept=True)` | PyModel form |
| Regularized regression (L2) | `ps.ridge("y","x", lambda_=1.0)` | `Ridge(lambda_=1.0)` | `lambda_` controls strength |
| Regularized regression (L1) | `ps.lasso("y","x", lambda_=1.0)` | — | `ElasticNet(alpha=1.0)` under the hood |
| Elastic net | `ps.elastic_net("y","x", lambda_=1.0, alpha=0.5)` | `ElasticNet` | `alpha` = L1 ratio |
| Robust regression | `ps.huber("y","x")` / `ps.quantile("y","x", tau=0.5)` | `Huber`, `Quantile`, `TheilSen`, `RANSAC` | outlier-resistant; SEs via `Huber`/`RANSAC(compute_inference=True)` |
| Effect size for a group comparison | `ps.cohens_d("a","b")` / `ps.rank_biserial("a","b")` | — | see polars-statistics-hypothesis-tests |
| Bootstrap CI for a mean (incl. dependent data) | `ps.bootstrap_mean_ci("x", block_length=...)` | — | `block_length=0` IID, `>0` time-series; see polars-statistics-hypothesis-tests |
| Count data | `ps.poisson("y","x")` / `ps.negative_binomial("y","x")` | `Poisson`, `NegativeBinomial` | NB for overdispersion |
| Count data with exposure / prior-regularised GLM | `ps.penalized_glm("y","x", family="poisson", offset="log_exposure")` | `PenalizedGLM` | priors as tuples, e.g. `priors=[None, ("normal", 0.0, 1.0)]`; see polars-statistics-regression |
| Survival / time-to-event with censoring | `ps.aft("time","event","x")` | `AFT` | `distribution=` weibull / lognormal / loglogistic / exponential; see polars-statistics-regression |
| Survival curve, or compare survival between groups (no covariates) | `ps.kaplan_meier("time","event")` / `ps.log_rank("time","event","arm")` | — | R `survfit` / `survdiff` (0.11.0); see polars-statistics-hypothesis-tests |
| Survival with covariates, proportional hazards | `ps.coxph("time","event","x1","x2")` / `ps.cox_zph(...)` | `CoxPH` | R `survival::coxph` / `cox.zph` (0.11.0); strata, weights, offsets, `(entry, time]` data; see polars-statistics-regression |
| Quantile-regression standard errors / p-values | `ps.quantile_summary("y","x", tau=0.5, se="nid")` | `Quantile().inference(X, y, se="nid")` | quantreg `summary.rq` (0.11.0); see polars-statistics-regression |
| Compare nested GLMs (likelihood ratio) or GLM SEs clustered by group | `ps.lr_test("y", reduced=["x1"], full=["x1","x2"])` | `.lr_test(reduced)` / `.cluster_vcov(x, y, clusters)` | R `anova(test="LRT")` / `sandwich::vcovCL` (0.11.0); see polars-statistics-regression |
| Positive, right-skewed outcome (costs, durations) | `ps.gamma("y","x")` | `Gamma` | expression form new in 0.11.0 |
| Has the distribution drifted? (distance + p-value) | `ps.wasserstein_test("x","y")` | — | `distance_normed` is evidently's drift score (0.11.0); see polars-statistics-hypothesis-tests |
| Binary outcome | `ps.logistic("y","x")` | `Logistic`, `LogisticRegression` | `Logistic`=lower-level; `LogisticRegression`=sklearn-style |
| Ordered outcome (low < medium < high, ratings, stages) | `ps.ordinal("grade","x")` / `ps.continuation_ratio(...)` | `Ordinal`, `ContinuationRatio` | R `rms::orm` / `MASS::polr` (0.14.0); cast a String outcome to `pl.Enum` for its order; see polars-statistics-regression |
| Unordered multi-class outcome | `ps.multinomial_logistic("y","x")` | `MultinomialLogistic` | sklearn objective, `C=float("inf")` = `nnet::multinom` (0.14.0) |
| Repeated measures with correlated errors within subjects | `ps.gls("y","x", group="id", correlation="ar1")` | `GLS` | R `nlme::gls` (0.14.0) |
| Is a treatment effect mediated? (indirect effect) | `ps.mediate("y","m","x")` | `Mediation` | R `mediation::mediate`, linear models (0.14.0) |
| How good is my classifier? (ROC, AUC vs. random, Brier) | `ps.auc("y","p")` / `ps.roc_curve("y","p")` / `ps.brier_score("y","p")` | — | per model: `group_by("model").agg(...)`; labels 0 / 1 or `pos_label=` (0.14.0); see polars-statistics-hypothesis-tests |
| Is my predicted probability calibrated? / external validation of a risk model | `ps.calibration_curve("y","p")` / `ps.val_prob("y","p")` | — | sklearn reliability bins + Wilson CI; `rms::val.prob` (0.14.0) |
| Precision / recall / F1 / MCC, confusion matrix | `ps.classification_metrics("y","pred", average="macro")` / `ps.confusion_matrix("y","pred")` | — | `average="binary"` with `pos_label=` (0.14.0) |
| Point-forecast accuracy (MAE, RMSE, MAPE, R²) or ranking quality (NDCG@k, MAP) | `ps.regression_metrics("y","pred")` / `ps.ranking_metrics("q","rel","score", k=10)` | — | `mape` / `smape` are fractions (0.14.0) |
| Harrell's C / Dxy of a risk score (also censored) | `ps.concordance("y","lp")` / `ps.rcorr_cens("time","event","pred")` | — | `survival::concordancefit` / `Hmisc::rcorr.cens` (0.14.0) |
| Flexible GLM (25 families) | `ps.alm("y","x", distribution="normal")` | `ALM` | Augmented Linear Model |
| Mixed effects | — | `GLMM()` | not available as expression |
| Tidy coefficient table | `ps.ols_summary("y","x")` | `.to_dict()` | `List[Struct]` ready for `.explode().unnest()` |
| Per-row predictions + intervals | `ps.ols_predict("y","x", interval="prediction")` | `.predict(X)` | expression returns struct with bounds |
| Online / streaming fit | — | `MomentAccumulator` + `OLS.fit_from_accumulator(acc)` | exact accumulation |
| R-style formula | `ps.ols_formula("y ~ x1 + x2 + x1:x2")` | — | handles `*`, `:`, `poly()`, `I()` |
| Which groups differ after ANOVA / Kruskal-Wallis | `ps.tukey_hsd("value","group")` / `ps.pairwise_t_test(...)` / `ps.dunn_test(...)` | — | long format (`values`, `groups`); see polars-statistics-anova |
| Adjust many p-values for multiple testing | `ps.p_adjust("p", method="BH")` | — | whole-column op, use `.over()` for independent families; see polars-statistics-anova |
| Shrink noisy per-group/per-store estimates toward the mean | `ps.eb_shrink("estimate","std_error")` | — | empirical Bayes (DerSimonian-Laird); see polars-statistics-regression |
| Overdispersed counts / positive data with random effects and an exposure offset | — | `GLMM.negative_binomial(...)` / `.gamma(...)` / `.tweedie(power=...)` | `offset=` on `fit`/`fit_crossed`; see polars-statistics-regression |
| One-sample mean vs. a reference value | `ps.ttest_1samp("x", mu=0.0)` | — | returns `estimate`, CI, and `cohens_d`; see polars-statistics-hypothesis-tests |
| Do two samples come from the same distribution? | `ps.ks_test_2sample("x","y")` / `ps.cvm_test_2sample("x","y")` | — | k samples: `ps.ad_test_ksamp("a","b","c")` |
| Are the residuals autocorrelated? | `ps.ljung_box("resid", lag=10)` / `ps.durbin_watson_test("resid","x1")` | — | `ps.acf` / `ps.pacf` for the correlogram; `fitdf=` for ARMA residuals |
| Is the error variance constant (heteroskedasticity)? | `ps.breusch_pagan("y","x1","x2")` / `ps.white_test("y","x1","x2")` | — | `lmtest::bptest`; robust SEs via `OLS.hc_vcov` |
| Does adding predictors improve the model? | `ps.nested_f_test("y", reduced=["x1"], full=["x1","x2"])` / `ps.anova_table("y","x1","x2")` | — | R `anova(lm, lm)`; `anova_type="II"` for `car::Anova` |
| Prediction / confidence intervals with standard errors | `ps.ols_predict("y","x", se=True)` | `.predict_se(X, interval="prediction")` | OLS, WLS, Ridge and the GLMs; see polars-statistics-results |
| Will a logistic fit diverge (separation)? | `ps.detect_separation("y","x1","x2")` | — | exact LP check before `ps.logistic` |
| Per-observation residuals/leverage/influence for a GLM in one call | `ps.augment("y","x", model="poisson")` | `.augment(x, y)` on the fitted PyModel | `broom::augment`-style; see polars-statistics-regression |

---

### sklearn Migration

```python
# verify: skip -- sklearn migration reference table (illustrative comment-annotated import; sklearn not installed)
# sklearn import                       polars-statistics equivalent
# ─────────────────────────────────────────────────────────────────
from sklearn.linear_model import (
    LinearRegression                 # → OLS(add_intercept=True)
    Ridge                            # → Ridge(lambda_=alpha)
    Lasso                            # → ElasticNet(lambda_=alpha, alpha=1.0)
    ElasticNet                       # → ElasticNet(lambda_=alpha, alpha=l1_ratio)
    HuberRegressor                   # → Huber(epsilon=epsilon)
    QuantileRegressor                # → Quantile(tau=quantile)
    TheilSenRegressor                # → TheilSen()
    RANSACRegressor                  # → RANSAC()
    BayesianRidge                    # → BayesianRidge()
    ARDRegression                    # → ARD()
    Lars                             # → LARS(method="lar")
    LassoLars                        # → LARS(method="lasso")
    PLSRegression                    # → PLS(n_components=n_components)
    IsotonicRegression               # → Isotonic()
    PassiveAggressiveRegressor       # → PassiveAggressive()
    LogisticRegression               # → LogisticRegression(C=C, penalty=penalty)
)
```

**Key parameter renames:**

| sklearn param | polars-statistics param | Notes |
|---------------|------------------------|-------|
| `fit_intercept=True` | `add_intercept=True` | Required rename |
| `alpha=` (regularization) | `lambda_=` | Renamed for mathematical clarity |
| `l1_ratio=` | `alpha=` | In `ElasticNet` — L1 ratio |
| `normalize=True` | Not available | Preprocess manually or use `PLS(scale=True)` |
| `.coef_` | `.coefficients` | Attribute rename |
| `.intercept_` | `.intercept` | Attribute rename |
| `.score(X, y)` | `.score(X, y)` | Returns R² — same semantics |

---

## Worked Examples

### Example 1: Whole-frame t-test

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "control":   [4.2, 3.8, 5.1, 4.6, 3.9],
    "treatment": [5.5, 6.1, 5.8, 6.3, 5.9],
})

result = df.select(ps.ttest_ind("control", "treatment").alias("t"))
print(ps.unnest(result, "t"))
# shape: (1, 7) with columns: statistic, p_value, df, mean_x, mean_y, ci_lower, ci_upper
```

### Example 2: Per-group OLS in a pipeline

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "region": ["N"] * 50 + ["S"] * 50,
    "sales":  rng.normal(100, 10, 100).tolist(),
    "price":  rng.normal(50, 5, 100).tolist(),
})

coefs = (
    df.group_by("region")
    .agg(ps.ols("sales", "price").alias("model"))
    .with_columns(pl.col("model").struct.field("r_squared").alias("r2"))
)
print(coefs.select("region", "r2"))
```

### Example 3: OLS PyModel — fit, inspect, predict

```python
from polars_statistics import OLS
import polars as pl
import numpy as np

rng = np.random.default_rng(0)
X = rng.standard_normal((100, 2))
y = X[:, 0] * 2.0 + X[:, 1] * 0.5 + rng.standard_normal(100) * 0.1

m = OLS(add_intercept=True).fit(X, y)
if m.is_fitted():
    print(m.summary())          # coefficient table
    yhat = m.predict(X)         # numpy array, shape (n,)
    print("R²:", round(m.r_squared, 4))
    print("AIC:", round(m.aic, 2))
```

### Example 4: Formula API

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(1)
df = pl.DataFrame({
    "y":  rng.standard_normal(50).tolist(),
    "x1": rng.standard_normal(50).tolist(),
    "x2": rng.standard_normal(50).tolist(),
})

# Main effects
df.select(ps.ols_formula("y ~ x1 + x2"))

# Full crossing (expands to x1 + x2 + x1:x2)
df.select(ps.ols_formula("y ~ x1 * x2"))

# Polynomial
df.select(ps.ols_formula("y ~ poly(x1, 2)"))
```

### Example 5: sklearn-style Ridge migration

```python
# verify: skip -- sklearn migration example (sklearn not installed in test environment; polars-statistics Ridge API shown in other examples)
import numpy as np

# Before (sklearn)
from sklearn.linear_model import Ridge as SkRidge
m_sk = SkRidge(alpha=0.5, fit_intercept=True).fit(X, y)

# After (polars-statistics) — exact drop-in
from polars_statistics import Ridge
m = Ridge(lambda_=0.5, add_intercept=True).fit(X, y)
print(m.coefficients)   # was m_sk.coef_
print(m.intercept)      # was m_sk.intercept_
print(m.r_squared)      # replaces m_sk.score(X, y)
```

### Example 6: Residual diagnostics and prediction SEs (0.10.0)

```python
import polars as pl
import polars_statistics as ps
from polars_statistics import OLS
import numpy as np

rng = np.random.default_rng(3)
x1, x2 = rng.standard_normal(80), rng.standard_normal(80)
y = 1.0 + 2.0 * x1 - x2 + rng.standard_normal(80)
df = pl.DataFrame({"y": y, "x1": x1, "x2": x2})

m = OLS(add_intercept=True).fit(df.select("x1", "x2").to_numpy(), y)
df = df.with_columns(pl.Series("resid", m.residuals))

checks = df.select(
    ps.ljung_box("resid", lag=5).alias("lb"),
    ps.durbin_watson_test("resid", "x1", "x2").alias("dw"),
    ps.breusch_pagan("y", "x1", "x2").alias("bp"),
    ps.nested_f_test("y", reduced=["x1"], full=["x1", "x2"]).alias("f"),
)
print(checks.select(pl.col(c).struct.field("p_value").alias(c) for c in checks.columns))

ci = m.predict_se(df.select("x1", "x2").to_numpy()[:3], interval="prediction")
print(ci["fit"], ci["lower"], ci["upper"])
```

---

## Gotchas / Notes

**Use `add_intercept=`, not `with_intercept=`**
The `with_intercept` parameter is deprecated as of v0.7.0 and emits a `FutureWarning`.
All new code should use `add_intercept=True/False`.

**Use `lambda_=` for regularization strength, not `alpha=`**
In `Ridge`, `ElasticNet`, `Lasso`, and their expression counterparts, the regularization
strength parameter is `lambda_`. Passing `alpha=` for this purpose will raise
`TypeError: unexpected keyword argument 'alpha'`. Note that `alpha` *does* exist in
`ElasticNet` as the L1 ratio — a different concept.

**`normalize=` does not exist**
There is no `normalize=` parameter anywhere in the library. Standardize inputs before
fitting if needed, or use `PLS(scale=True)` for the PLS model.

**`one_way_anova` and `kruskal_wallis` require wide-format input**
Pass one column per ANOVA group. Do not use a long-format value+group pair.
Correct: `df.select(ps.one_way_anova("ctrl", "treat_a", "treat_b"))`.
Wrong: `df.group_by("group").agg(ps.one_way_anova("value"))`.

**`icc`: pass each rater as a separate positional argument**
The current API takes each rater column as a positional argument (rows = subjects).
Passing a single matrix column produces wrong results without raising an error.
Correct: `ps.icc("rater1", "rater2", "rater3", icc_type="icc2")`.

**Add `.alias("name")` before calling `ps.unnest()`**
Expression results are unnamed by default. If you aggregate multiple expressions in one
`group_by().agg()`, each needs an alias so `unnest` knows which struct column to expand.
`ps.unnest(result)` auto-detects the struct column only when exactly one struct column
exists in the DataFrame.

**Accessing unfitted properties raises `PyRuntimeError`**
Calling `.coefficients`, `.r_squared`, etc. on an unfitted model raises
`PyRuntimeError("Model not fitted")`. Always call `.is_fitted()` first, or wrap in
`try/except PyRuntimeError`.

**PyModels drop NaN rows; expressions follow `null_policy`**
Since 0.10.0, `OLS().fit(X, y)` with NaN in `X` or `y` silently drops those rows (R
`na.omit`) instead of raising. Check `n_observations` if you expected every row to be used.
The expression API is unaffected and keeps following `null_policy`.

**Version string vs. frontmatter version**
`ps.__version__` and this skill's frontmatter `version` both read `"0.15.0"`. If an
older version is installed, 0.8.0 additions such as `ps.augment`, `ps.tukey_hsd`,
`PenalizedGLM`, and `AFT` are missing — upgrade with `pip install -U polars-statistics`.
Likewise the 0.10.0 additions (`ps.ttest_1samp`, `ps.ljung_box`, `ps.breusch_pagan`,
`predict_se`, ...) need a 0.10.0 install. The 0.11.0 additions (`ps.kaplan_meier`, `CoxPH`,
`ps.wasserstein_test`, `na_action=`, ...) need a 0.11.0 install.

---

## See also

- `polars-statistics-hypothesis-tests` — t-tests, Mann-Whitney, Kruskal-Wallis, normality
  tests, correlation, chi-square, TOST equivalence tests, MMD/energy distance
- `polars-statistics-anova` — one-way, two-way, repeated-measures ANOVA; ICC
- `polars-statistics-regression` — 40+ PyModel classes, regression expressions, diagnostics,
  R-style formula parser
- `polars-statistics-results` — unnest/struct\_to\_dict helpers, `to_dict()`/`summary()` on
  PyModels, error handling, `.pyi` type stubs
