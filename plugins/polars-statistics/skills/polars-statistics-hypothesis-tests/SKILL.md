---
name: polars-statistics-hypothesis-tests
description: Use polars-statistics hypothesis tests — run one-sample / two-sample / paired t-tests, Mann-Whitney, Kruskal-Wallis, normality tests, correlation tests, chi-square, Fisher's exact, TOST equivalence tests, two-sample KS / Anderson-Darling k-sample / Cramér-von Mises / Epps-Singleton distribution tests, MMD (several kernels, univariate or multivariate), energy distance, Wasserstein distance and its permutation test, effect sizes (Cohen's d, rank-biserial), Jarque-Bera normality, ACF/PACF, Ljung-Box/Box-Pierce and Durbin-Watson autocorrelation tests, Kaplan-Meier survival curves and the log-rank test, IID or block (stationary/circular/moving-block) bootstrap confidence intervals, Diebold-Mariano / SPA / Model Confidence Set forecast comparison, or model evaluation (ROC / PR / calibration curves, AUC with its random-classifier p-value, Brier, log-loss, confusion matrix and classification / regression / ranking metric suites, Harrell's concordance, rcorr.cens, lrm stats and val.prob), or data drift monitoring (PSI, Kullback-Leibler, Jensen-Shannon, Hellinger, TVD / z / chi-squared / G drift tests, evidently-style column_drift, dataset_drift and drift_report), or model monitoring against a fitted reference (isotonic / Platt score calibration, PCA, NannyML-style reconstruction drift, threshold bands, CBPE performance estimation without labels, embedding drift) as Polars expressions.
version: "0.14.1"
user-invocable: false
---

## Overview

polars-statistics exposes 70 hypothesis-test expression functions across eleven families plus
10 PyModel test classes and the `MovingBlockBootstrap` resampler (count: every public
function in `exprs/parametric.py`, `nonparametric.py`, `distributional.py`, `correlation.py`,
`categorical.py`, `modern.py`, `tost.py`, `resampling.py`, `timeseries.py`, `survival.py`,
and `forecast.py`, excluding the three ANOVA builders documented under polars-statistics-anova
and private `_`-prefixed helpers), plus 21 model-evaluation functions in `exprs/evaluation.py`
(new in 0.14.0, Group M), 14 data-drift functions in `exprs/drift.py` (new in 0.14.0,
Group N), and 14 monitoring functions in `exprs/monitoring.py` / `exprs/embedding.py` with
five fitted-reference classes (new in 0.14.0, Group O). Expression functions integrate
with Polars `group_by`, `over`, and lazy pipelines; PyModel classes follow an sklearn-style
`.fit(x, y)` interface on NumPy arrays.

- **Expression API**: `df.select(ps.ttest_ind("a", "b"))` or `df.group_by("cohort").agg(ps.pearson("x", "y"))`
- **PyModel API**: `from polars_statistics import TTestInd; m = TTestInd().fit(x, y)`

All expression results are Polars Struct columns. Use `ps.unnest(df, "col")` or
`.struct.field("p_value")` to extract individual fields. See
polars-statistics-results for full result-extraction patterns.

---

## When to use this skill

Route here when the user asks to:

- Run a t-test, Welch's test, paired t-test, or one-sample t-test (`ttest_ind`, `ttest_paired`, `ttest_1samp`)
- Check variance equality (`brown_forsythe`, `yuen_test`)
- Compare two non-parametric samples (`mann_whitney_u`, `wilcoxon_signed_rank`, `brunner_munzel`)
- Compare three or more groups non-parametrically (`kruskal_wallis`)
- Test for normality or distributional fit (`shapiro_wilk`, `dagostino`)
- Test whether two or more samples share a distribution (`ks_test_2sample`, `ad_test_ksamp`, `cvm_test_2sample`, `epps_singleton_test`)
- Check a series or regression residuals for autocorrelation (`acf`, `pacf`, `ljung_box`, `box_pierce`, `durbin_watson_test`)
- Estimate a survival curve or compare survival between groups without a model (`kaplan_meier`, `log_rank`)
- Compare forecast accuracy (`diebold_mariano`, `clark_west`, `spa_test`, `mspe_adjusted`, `model_confidence_set`, `permutation_t_test`)
- Compute correlation with significance (Pearson, Spearman, Kendall, distance, partial, semi-partial, ICC)
- Test proportions or contingency tables (`binom_test`, `chisq_test`, `fisher_exact`, `mcnemar_test`, etc.)
- Measure agreement (`cohen_kappa`, `cramers_v`, `phi_coefficient`)
- Compare distributions with a modern kernel method (`mmd_test`, `mmd_test_nd`, `energy_distance`, `energy_distance_nd`) or measure their distance (`wasserstein_distance`, `wasserstein_test`)
- Run equivalence or TOST tests (`tost_t_test_one_sample`, `tost_bootstrap`, etc.)
- Compute an effect size (`cohens_d`, `cohens_d_one_sample`, `rank_biserial`, `matched_pairs_rank_biserial`, `rank_biserial_from_u`)
- Test for normality via Jarque-Bera (`jarque_bera`)
- Build a bootstrap confidence interval for a mean, median, or standard deviation, IID or block bootstrap for dependent data (`bootstrap_mean_ci`, `bootstrap_ci`, `MovingBlockBootstrap`)
- Get a conditional (R `fisher.test`-style) odds ratio (`fisher_exact_conditional`)
- Evaluate a classifier or a risk model: ROC / PR / calibration curves, AUC and its p-value, Brier, log-loss, confusion matrix, precision / recall / F1 / MCC (`roc_curve`, `pr_curve`, `calibration_curve`, `auc`, `auc_null_p_value`, `brier_score`, `log_loss`, `confusion_matrix`, `classification_metrics`)
- Score point forecasts or rankings (`regression_metrics`, `ndcg_at_k`, `ranking_metrics`)
- Monitor data drift between a reference and a current sample: PSI, KL / Jensen-Shannon / Hellinger divergences, TVD / z / chi-squared / G drift tests, evidently's per-column decision with its automatic test choice, the dataset-level rule and a frame-vs-frame report (`psi`, `kl_divergence`, `jensen_shannon`, `hellinger`, `binned_proportions`, `tvd_test`, `drift_z_test`, `chisq_drift`, `g_drift`, `column_drift`, `dataset_drift`, `drift_report`)
- Compute Harrell's accuracy indexes — C / Dxy / gamma / tau-a, censored C, `rms::lrm` stats, `rms::val.prob` external validation, g-index, effective sample size (`concordance`, `rcorr_cens`, `lrm_stats`, `val_prob`, `gini_md`, `effective_sample_size`, `r2_measures`, `nagelkerke_r2`)
- Monitor a deployed model against a fitted reference: calibrate scores (isotonic / Platt), PCA scores and reconstructions, NannyML's multivariate reconstruction drift per chunk, alert bands from reference chunks, CBPE estimated performance of unlabelled chunks and realized performance once labels arrive, drift of embedding columns (`IsotonicCalibrator`, `PlattCalibrator`, `PCA`, `ReconstructionDrift`, `CBPE`, `calibrate`, `pca_transform`, `reconstruction_error`, `threshold_band`, `threshold_alert`, `cbpe_estimate`, `realized_performance`, `embedding_distance_drift`, `embedding_ratio_drift`, `embedding_mmd_drift`)
- Use any of the keywords: hypothesis test, p-value, statistical significance, nonparametric, normality, correlation coefficient, equivalence, two-one-sided test, chi-square, Fisher exact, effect size, Cohen's d, rank-biserial, Jarque-Bera, bootstrap confidence interval, Kolmogorov-Smirnov, Anderson-Darling, Cramér-von Mises, autocorrelation, Ljung-Box, Durbin-Watson, Kaplan-Meier, survival curve, log-rank, block bootstrap, forecast comparison, Model Confidence Set, ROC curve, AUC, precision-recall, calibration curve, Brier score, log loss, confusion matrix, F1, MCC, NDCG, concordance index, Somers' Dxy, val.prob, data drift, population stability index, PSI, KL divergence, Jensen-Shannon, Hellinger distance, total variation distance, evidently, feature drift, dataset drift, model monitoring, NannyML, CBPE, performance estimation without labels, isotonic calibration, Platt scaling, PCA, reconstruction error, multivariate drift, threshold band, alert, embedding drift, MMD drift

**Do NOT route here for:**
- ANOVA (one-way, two-way, repeated-measures) -> polars-statistics-anova
- Regression models -> polars-statistics-regression
- Fitting the regression whose residuals you test (OLS etc.) -> polars-statistics-regression
- Survival regression with covariates (AFT models) -> polars-statistics-regression
- Fitting the classifier you evaluate (logistic, ordinal, multinomial) -> polars-statistics-regression

---

## API Reference

### Group A — Parametric Tests (`exprs/parametric.py`)

All Group A functions return `struct{statistic: f64, p_value: f64}` unless noted.

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.ttest_ind(x, y, alternative="two-sided", equal_var=False, mu=0.0, conf_level=0.95)
ps.ttest_paired(x, y, alternative="two-sided", mu=0.0, conf_level=0.95)
ps.ttest_1samp(x, mu=0.0, alternative="two-sided", conf_level=0.95)
ps.brown_forsythe(x, y)
ps.yuen_test(x, y, trim=0.2, alternative="two-sided", conf_level=0.95)
```

**Parameters:**

| Parameter | Type | Values | Default |
|-----------|------|--------|---------|
| `alternative` | str | `"two-sided"`, `"less"`, `"greater"` | `"two-sided"` |
| `equal_var` | bool | `True` (Student), `False` (Welch) | `False` |
| `mu` | float | location shift under H0 | `0.0` |
| `conf_level` | float | confidence level for CI | `0.95` |
| `trim` | float | proportion to trim each tail (Yuen) | `0.2` |

**Notes:**
- `ttest_ind` with `equal_var=False` runs Welch's t-test (default). Use `equal_var=True` for
  Student's t-test (assumes equal variances).
- `brown_forsythe` takes only two sample columns and has no `alternative` parameter.
- ANOVA functions (`one_way_anova`, `two_way_anova`, `repeated_measures_anova`) live in
  `exprs/parametric.py` but are documented under polars-statistics-anova.

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `ttest_ind`, `ttest_paired` | `statistic`, `p_value`, then (0.11.0) `df`, `mean_x`, `mean_y`, `ci_lower`, `ci_upper` |
| `ttest_1samp` | `statistic`, `df`, `p_value`, `estimate`, `ci_lower`, `ci_upper`, `cohens_d` |
| `brown_forsythe` | `statistic`, `p_value`, then (0.11.0) `df1` (k - 1), `df2` (N - k) |
| `yuen_test` | `statistic`, `p_value`, then (0.11.0) `df`, `diff`, `trimmed_mean_x`, `trimmed_mean_y`, `ci_lower`, `ci_upper` |

Since 0.11.0 the two-sample expressions carry the same values as their classes, as trailing
fields (the first two fields are unchanged). `ttest_ind` / `ttest_paired` match R `t.test`:
`df` is the Welch-Satterthwaite (or pooled) df and `ci_lower`/`ci_upper` the `conf_level`
interval for the mean difference (one-sided alternatives give an infinite bound). For
`ttest_paired`, `mean_x` is the mean difference `mean(x - y)` and `mean_y` is NaN (as the
`TTestPaired` class). `yuen_test` matches `WRS2::yuen`: `diff = trimmed_mean_x -
trimmed_mean_y` and its CI is always two-sided. `brown_forsythe` matches
`car::leveneTest(center = median)`. Errors give all-NaN structs.

`ttest_1samp` (new in 0.10.0) matches R `t.test(x, mu = mu, alternative =, conf.level =)`:
`estimate` is the sample mean, `ci_lower`/`ci_upper` the interval for the mean (one-sided
alternatives give an infinite bound), and `cohens_d = (mean(x) - mu) / sd(x)` (same as
`cohens_d_one_sample`). Non-finite values are dropped; fewer than 2 finite observations
give an all-NaN struct. `conf_level` outside `(0, 1)` raises `ValueError` at build time.

---

### Group B — Non-parametric Tests (`exprs/nonparametric.py`)

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.mann_whitney_u(x, y, alternative="two-sided", continuity_correction=True, exact=False, conf_level=None, mu=None)
ps.wilcoxon_signed_rank(x, y, alternative="two-sided", continuity_correction=True, exact=False, conf_level=None, mu=None)
ps.kruskal_wallis(*groups)
ps.brunner_munzel(x, y, alternative="two-sided", alpha=None)
```

**Parameters:**

| Parameter | Type | Values / Notes | Default |
|-----------|------|---------------|---------|
| `alternative` | str | `"two-sided"`, `"less"`, `"greater"` | `"two-sided"` |
| `continuity_correction` | bool | apply continuity correction | `True` |
| `exact` | bool | compute exact p-value (slow for large n) | `False` |
| `conf_level` | float or None | pass a float to get Hodges-Lehmann CI | `None` |
| `mu` | float or None | location shift under H0 | `None` |
| `alpha` | float or None | significance level for Brunner-Munzel CI | `None` |

**Notes:**
- `conf_level` and `mu` for `mann_whitney_u` and `wilcoxon_signed_rank` are `Optional[float]`
  defaulting to `None`. Pass them only when you want a confidence interval or non-zero location
  shift — omitting them skips the Hodges-Lehmann estimator (faster).
- `kruskal_wallis` accepts two or more group columns as positional arguments (wide format — one
  column per group). See the gotchas section about stacked / long data.
- If `kruskal_wallis` is significant, follow up with `ps.dunn_test(values, groups)` (long
  format — see the `polars-statistics-anova` skill) to find which pairs of groups differ.
- **Multiple-testing correction:** adjusting a family of p-values for multiple comparisons
  (Holm, Hochberg, Hommel, Bonferroni, BH/fdr, BY) is `ps.p_adjust(p, method=)` — see the
  `polars-statistics-anova` skill's post-hoc section.

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `mann_whitney_u`, `wilcoxon_signed_rank` | `statistic`, `p_value`, `estimate`, `ci_lower`, `ci_upper` |
| `kruskal_wallis` | `statistic`, `p_value`, `df` (trailing since 0.11.0; `k - 1`) |
| `brunner_munzel` | `statistic`, `p_value`, `df`, `estimate`, `ci_lower`, `ci_upper` (trailing since 0.11.0) |

`brunner_munzel`: `df` is the Welch-Satterthwaite df, `estimate` is P(X < Y) + 0.5 P(X = Y) and
`ci_lower`/`ci_upper` the two-sided `1 - alpha` CI for it (`NaN` when `alpha=None`, the default).

`estimate` is the Hodges-Lehmann location-shift estimate; `estimate`/`ci_lower`/`ci_upper` are
`NaN` unless `conf_level` is given, matching R's `wilcox.test`, which only reports
`estimate`/`conf.int` when `conf.int = TRUE`. A one-sided `alternative` ("less"/"greater") may
give an infinite bound. Values match R `wilcox.test(..., conf.int = TRUE)` exactly (confirmed
against the live `df.select(...).schema`: both expressions return a 5-field struct).

---

### Group C — Distributional Tests (`exprs/distributional.py`)

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.shapiro_wilk(x)
ps.dagostino(x)
ps.jarque_bera(x)
```

**Notes:**
- `shapiro_wilk`: tests normality using the Shapiro-Wilk W statistic. Appropriate for
  `n = 3..5000`. Returns `struct{statistic: f64, p_value: f64}`. Since anofox-statistics
  0.4.3, `n <= 11` p-values are computed from the R-exact small-sample distribution
  (previously an asymptotic approximation for all `n`).
- `dagostino`: D'Agostino-Pearson K² omnibus test combining skewness and kurtosis.
  Requires `n >= 20`. Returns `struct{statistic: f64, p_value: f64, z_skewness: f64,
  z_kurtosis: f64}` (z-scores trailing since 0.11.0; R `moments::agostino.test` /
  `anscombe.test`; `statistic = z_skewness² + z_kurtosis²`).
- `jarque_bera`: asymptotic chi-squared(2) test on sample skewness and excess kurtosis,
  matching R `tseries::jarque.bera.test`. Returns
  `struct{statistic: f64, p_value: f64, skewness: f64, kurtosis: f64, n: u32}`. Requires
  at least 3 finite, non-constant values; fewer values, non-finite input, or constant
  data degrade to an all-NaN struct with `n == 0` (never an exception).

#### Two-sample and k-sample distribution tests (`exprs/nonparametric.py`, new in 0.10.0)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.ks_test_2sample(x, y, alternative="two-sided", exact=None)
ps.cvm_test_2sample(x, y, method="auto")
ps.ad_test_ksamp(*samples, midrank=True)
ps.epps_singleton_test(x, y, t=None)
```

| Function | R / scipy reference | Options | Output fields |
|----------|---------------------|---------|---------------|
| `ks_test_2sample` | R `ks.test(x, y)` | `alternative`: `"two-sided"`, `"less"`, `"greater"`; `exact`: `None` = exact when `n_x * n_y < 10000` (as R), `True`/`False` to force | `statistic`, `p_value`, `exact` (bool: which p-value was computed) |
| `cvm_test_2sample` | `scipy.stats.cramervonmises_2samp` statistic | `method`: `"auto"` (exact when `max(n_x, n_y) <= 20`), `"exact"`, `"asymptotic"` | `statistic`, `p_value`, `exact` |
| `ad_test_ksamp` | R `kSamples::ad.test(method = "asymptotic")` | `midrank=True` = version 2 (`A2akN`, for ties; scipy default), `False` = version 1 | `ad` (criterion), `statistic` (standardized `T.AD`), `p_value` |
| `epps_singleton_test` | `scipy.stats.epps_singleton_2samp` | `t`: positive evaluation points, default `[0.4, 0.8]` | `statistic`, `p_value`, `df` (u32) |

Notes:
- `alternative="greater"` in `ks_test_2sample` uses `D+ = max(F_x - F_y)` (the CDF of `x`
  lies above that of `y`), as R.
- `ad_test_ksamp` takes each sample as its own column (wide, like `kruskal_wallis`) and
  raises `ValueError` with fewer than two. Its p-value is not capped to `[0.001, 0.25]` as
  scipy's is.
- `cvm_test_2sample` exact p-values with ties are the conditional ones, which differ from
  scipy's no-ties distribution.
- `epps_singleton_test` needs at least 5 observations per sample; it also suits discrete
  data, where KS is conservative.
- Null/NaN values are dropped; `+-Inf` ranks as an extreme value (KS, CvM). Degenerate
  input gives NaN, never an exception.

---

### Group D — Correlation Tests (`exprs/correlation.py`)

```python
# verify: skip -- function signature reference (not runnable Python; covariates: list uses type annotation syntax)
ps.pearson(x, y, conf_level=0.95)
ps.spearman(x, y, conf_level=0.95)
ps.kendall(x, y, variant="b")
ps.distance_cor(x, y, n_permutations=999, seed=None)
ps.partial_cor(x, y, covariates: list)
ps.semi_partial_cor(x, y, covariates: list)
ps.icc(*rater_cols, icc_type="icc2")
```

**Parameters:**

| Parameter | Type | Values / Notes | Default |
|-----------|------|---------------|---------|
| `conf_level` | float | confidence level for CI bounds | `0.95` |
| `variant` | str | `"a"` (tau-a), `"b"` (adjusted for ties), `"c"` (Stuart tau-c) | `"b"` |
| `n_permutations` | int | permutations for distance correlation p-value | `999` |
| `seed` | int or None | RNG seed for reproducibility | `None` |
| `covariates` | list | column names or expressions to partial out | — |
| `icc_type` | str | see ICC type table below | `"icc2"` |

**ICC type values:**

| `icc_type` | Model | Unit |
|------------|-------|------|
| `"icc1"` | One-way random | Single rater |
| `"icc2"` | Two-way random (default) | Single rater |
| `"icc3"` | Two-way mixed | Single rater |
| `"icc1k"` | One-way random | Average of k raters |
| `"icc2k"` | Two-way random | Average of k raters |
| `"icc3k"` | Two-way mixed | Average of k raters |

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `pearson`, `spearman` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `kendall` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `distance_cor` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n`, `dcov`, `dvar_x`, `dvar_y` (last three trailing since 0.11.0) |
| `partial_cor`, `semi_partial_cor` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `icc` | `icc`, `f_value`, `df1`, `df2`, `p_value`, `ci_lower`, `ci_upper`, `n_subjects`, `n_raters` |

`distance_cor`: `dcov`, `dvar_x`, `dvar_y` are the V-statistic distance covariance / variances
(square roots, as R `energy::dcov`); `ci_lower`/`ci_upper` are always `NaN` placeholders. With
`n_permutations=0` the `p_value` is exactly `1.0` — a placeholder, not a test result.

**ICC gotcha — separate rater columns required:**
Pass each rater as a separate positional column argument. Rows represent subjects.
Do NOT pass a single matrix column — that gives silently wrong results.

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(11)
n_subjects = 20
df_icc_ref = pl.DataFrame({
    "rater1": rng.normal(5, 1, n_subjects).tolist(),
    "rater2": (rng.normal(5, 1, n_subjects) + rng.normal(0, 0.3, n_subjects)).tolist(),
    "rater3": (rng.normal(5, 1, n_subjects) + rng.normal(0, 0.3, n_subjects)).tolist(),
})

# Correct: three separate rater columns (rows = subjects)
df_icc_ref.select(ps.icc("rater1", "rater2", "rater3", icc_type="icc2"))

# Wrong: single matrix column — silently incorrect, no error raised
# df.select(ps.icc("ratings_matrix_column"))  # DO NOT DO THIS
```

**Note on ICC in ANOVA context:** ICC is computed from an ANOVA variance decomposition.
`icc_type="icc1"` assumes a one-way random-effects model (equivalent to one-way ANOVA);
`icc_type="icc2"` and `icc_type="icc3"` assume two-way models that account for rater effects.
For ANOVA expressions themselves (F-statistic, eta-squared), see polars-statistics-anova.

---

### Group E — Categorical Tests (`exprs/categorical.py`)

#### Scalar-argument functions

These functions take scalar integer values, not column references. Call them in
`pl.select(...)` or standalone — no DataFrame row context:

```python
# verify: skip -- function signature reference (not runnable Python; successes: int, a: int etc. use type annotation syntax)
ps.binom_test(successes: int, n: int, p0=0.5, alternative="two-sided", conf_level=0.95)
ps.prop_test_one(successes: int, n: int, p0=0.5, alternative="two-sided", conf_level=0.95)
ps.prop_test_two(successes1: int, n1: int, successes2: int, n2: int, alternative="two-sided", correction=False, conf_level=0.95)
ps.fisher_exact(a: int, b: int, c: int, d: int, alternative="two-sided", conf_level=0.95)
ps.fisher_exact_conditional(a: int, b: int, c: int, d: int, alternative="two-sided", conf_level=0.95)
ps.mcnemar_test(a: int, b: int, c: int, d: int, correction=False)
ps.mcnemar_exact(a: int, b: int, c: int, d: int)
ps.phi_coefficient(a: int, b: int, c: int, d: int)
```

For `fisher_exact`, `fisher_exact_conditional`, `mcnemar_test`, `mcnemar_exact`, and
`phi_coefficient`, `a`, `b`, `c`, `d` are the four cells of a 2x2 contingency table in
row-major order: `[[a, b], [c, d]]`.

**`conf_level` (default `0.95`, unchanged behaviour at the default):** controls the
reported interval on `binom_test` (Clopper-Pearson), `prop_test_one`/`prop_test_two`
(Wilson score), and `fisher_exact`/`fisher_exact_conditional`. One-sided `alternative`
values (`"less"`/`"greater"`) give a one-sided interval on all of these, matching R's
`binom.test`/`prop.test`/`fisher.test`. An invalid `conf_level` (outside `(0, 1)`) yields
a NaN interval, never an exception.

**`fisher_exact` vs `fisher_exact_conditional`:** `fisher_exact` reports the *sample* odds
ratio (`ad/bc`) with a two-sided Woolf (logit) interval at `conf_level` — fast, but not
full R `fisher.test` semantics. `fisher_exact_conditional` reports R `fisher.test`'s
conditional maximum-likelihood odds ratio and the exact conditional interval (one-sided
for one-sided `alternative`: `"greater"` gives `ci_upper = +inf`, `"less"` gives
`ci_lower = 0.0`). The two share the same `p_value`.

#### Contingency-table column functions

These functions accept a flattened contingency table stored in a Polars column called `data`,
along with dimension parameters:

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.chisq_test(data, n_rows=2, n_cols=2, correction=False)
ps.g_test(data, n_rows=2, n_cols=2)
ps.cohen_kappa(data, n_categories=2, weighted=False)
ps.cramers_v(data, n_rows=2, n_cols=2)
ps.contingency_coef(data, n_rows=2, n_cols=2)
```

The `data` argument is a column name containing the contingency table cells flattened
row-by-row into a UInt32 column. For a 2x2 table `[[a, b], [c, d]]` pass four rows.

#### Goodness-of-fit

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.chisq_goodness_of_fit(observed, expected=None)
```

If `expected` is `None`, the test assumes a uniform distribution over all categories.
Pass an explicit `expected` column for non-uniform expected frequencies.

**`alternative` parameter values** (where applicable): `"two-sided"`, `"less"`, `"greater"`

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `binom_test`, `prop_test_one`, `prop_test_two` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `chisq_test` | `statistic`, `p_value`, `df`, `n`, `expected`, `residuals` (`list[list[f64]]`, one inner list per table row; Pearson residuals `(o - e) / sqrt(e)`; 0.11.0) |
| `g_test` | `statistic`, `p_value`, `df`, `n`, `expected` (`list[list[f64]]`, 0.11.0) |
| `chisq_goodness_of_fit` | `statistic`, `p_value`, `df`, `n`, `expected`, `residuals` (`list[f64]`, per category, 0.11.0) |
| `mcnemar_test` | `statistic`, `p_value`, `df`, `n` |
| `fisher_exact` | `statistic` (sample odds ratio `ad/bc`), `p_value`, `ci_lower`, `ci_upper` (Woolf interval) |
| `fisher_exact_conditional` | `statistic` (conditional MLE odds ratio), `p_value`, `ci_lower`, `ci_upper` (exact conditional interval) |
| `mcnemar_exact` | `statistic`, `p_value` |
| `cohen_kappa` | `estimate` (kappa), `statistic` (z = kappa / se), `p_value`, `se`, `ci_lower`, `ci_upper` (95% Wald) |
| `phi_coefficient`, `cramers_v`, `contingency_coef` | `estimate`, then `statistic`, `p_value`, `se`, `ci_lower`, `ci_upper` — all NaN (upstream has no test for these) |

**Changed in 0.11.0:** the association measures' `statistic` used to hold the standard
error; it now holds the z statistic and the SE is in `se`. Read `se` for the SE. The kappa
SE is upstream's approximation (it differs from `psych::cohen.kappa`'s Fleiss-Cohen-Everitt
SE), so treat kappa's `statistic`, `p_value` and interval as approximate. For the test of
independence behind V, phi or C use `chisq_test`.

---

### Group F — Modern Tests (`exprs/modern.py`)

```python
# verify: skip -- function signature reference (not runnable Python; x_cols: list, y_cols: list use type annotation syntax)
ps.energy_distance(x, y, n_permutations=999, seed=None)
ps.energy_distance_nd(x_cols: list, y_cols: list, n_permutations=999, seed=None)
ps.mmd_test(x, y, n_permutations=999, seed=None, bandwidth="median",
            kernel="gaussian", degree=2, scale=1.0, offset=1.0)
ps.mmd_test_nd(x_cols: list, y_cols: list, n_permutations=999, seed=None, bandwidth="median",
               kernel="gaussian", degree=2, scale=1.0, offset=1.0)
ps.wasserstein_distance(x, y, p=1.0)
ps.wasserstein_test(x, y, p=1.0, n_permutations=999, seed=None)
```

**Parameters:**

| Parameter | Type | Notes | Default |
|-----------|------|-------|---------|
| `n_permutations` | int | permutation iterations for p-value | `999` |
| `seed` | int or None | RNG seed for reproducibility | `None` |
| `bandwidth` (`mmd_test*`) | `"median"` or float | Gaussian / Laplacian kernel bandwidth `h`; `"median"` = median heuristic `max(median(dist(c(x, y))), 0.01)` (n-d: `dist(rbind(X, Y))`), a positive float fixes it | `"median"` |
| `kernel` (`mmd_test*`, 0.11.0) | str | `"gaussian"` `exp(-d^2/(2h^2))`, `"laplacian"` `exp(-d_1/h)`, `"linear"` `a.b`, `"polynomial"` `(scale a.b + offset)^degree` | `"gaussian"` |
| `degree`, `scale`, `offset` | int, float, float | polynomial-kernel options | `2`, `1.0`, `1.0` |
| `p` (`wasserstein_*`) | float >= 1 | order of the Wasserstein distance | `1.0` |
| `x_cols` | list | column names for sample X (multivariate) | — |
| `y_cols` | list | column names for sample Y (multivariate) | — |

**Notes:**
- `energy_distance`: univariate two-sample energy distance test. Detects differences in
  location, scale, and shape simultaneously.
- `energy_distance_nd`: multivariate extension. `x_cols` and `y_cols` must have equal length
  (the dimension `d`). Raises `ValueError` if lengths differ or either list is empty.
- `mmd_test`: Maximum Mean Discrepancy test using a Gaussian kernel. More sensitive than
  energy distance for high-dimensional or scale-matched distributions. A `bandwidth` that is
  neither `"median"` nor a positive finite number raises `ValueError`.
- `mmd_test_nd` (0.11.0): multivariate MMD on the rows of `x_cols` / `y_cols` (same
  column rules as `energy_distance_nd`).
- `wasserstein_distance` (0.11.0): p-Wasserstein distance, R `transport::wasserstein1d`.
  `wasserstein_test` adds `distance_normed` (`distance / max(sd(x), 0.001)`, population SD of
  the reference `x`; evidently's drift score) and a permutation `p_value`
  (`n_permutations=0` skips it: NaN). `p < 1` raises `ValueError`.
- `energy_distance` and `energy_distance_nd` return `struct{statistic: f64, p_value: f64}`;
  `mmd_test` / `mmd_test_nd` return `struct{statistic: f64, p_value: f64, bandwidth: f64}`
  (`bandwidth` is the value actually used, NaN for the linear and polynomial kernels);
  `wasserstein_distance` returns `struct{distance}`, `wasserstein_test`
  `struct{distance, distance_normed, p_value}`.

---

### Group G — TOST Equivalence Tests (`exprs/tost.py`)

```python
# verify: skip -- function signature reference (not runnable Python; successes: int, n: int use type annotation syntax)
ps.tost_t_test_one_sample(x, mu=0.0, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05)
ps.tost_t_test_two_sample(x, y, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05, pooled=False)
ps.tost_t_test_paired(x, y, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05)
ps.tost_correlation(x, y, method="pearson", rho_null=0.0, bounds_type="symmetric", delta=0.3, lower=-0.3, upper=0.3, alpha=0.05)
ps.tost_prop_one(successes: int, n: int, p0=0.5, bounds_type="symmetric", delta=0.1, lower=-0.1, upper=0.1, alpha=0.05)
ps.tost_prop_two(successes1: int, n1: int, successes2: int, n2: int, bounds_type="symmetric", delta=0.1, lower=-0.1, upper=0.1, alpha=0.05)
ps.tost_wilcoxon_paired(x, y, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05)
ps.tost_wilcoxon_two_sample(x, y, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05)
ps.tost_bootstrap(x, y, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05, n_bootstrap=1000, seed=None)
ps.tost_yuen(x, y, trim=0.2, bounds_type="symmetric", delta=0.5, lower=-0.5, upper=0.5, alpha=0.05)
```

**`bounds_type` values:**

| Value | Behaviour |
|-------|-----------|
| `"symmetric"` | Uses `delta` as both bounds: lower = `-delta`, upper = `+delta` |
| `"raw"` | Uses `lower` and `upper` directly |
| `"cohen_d"` | Interprets `delta` as Cohen's d effect size (t-test variants only) |

**Additional parameters:**

| Parameter | Applies to | Notes | Default |
|-----------|------------|-------|---------|
| `method` | `tost_correlation` | `"pearson"` or `"spearman"` | `"pearson"` |
| `rho_null` | `tost_correlation` | null correlation value | `0.0` |
| `pooled` | `tost_t_test_two_sample` | use pooled variance | `False` |
| `trim` | `tost_yuen` | proportion to trim each tail | `0.2` |
| `n_bootstrap` | `tost_bootstrap` | bootstrap iterations | `1000` |
| `seed` | `tost_bootstrap` | RNG seed | `None` |
| `alpha` | all | significance level | `0.05` |

**Output struct fields (all TOST functions):**
`estimate`, `ci_lower`, `ci_upper`, `bound_lower`, `bound_upper`, `tost_p_value`, `equivalent`, `alpha`, `n`,
then (0.11.0) `lower_statistic`, `lower_p_value`, `upper_statistic`, `upper_p_value`, `df`

- `equivalent`: boolean — `True` if TOST concludes equivalence at level `alpha`.
- `tost_p_value`: the larger of the two one-sided p-values (equivalence requires both less than `alpha`).
- `lower_*`: one-sided test of H0: effect <= `bound_lower`; `upper_*`: H0: effect >= `bound_upper`.
  t statistics for the t-test and Yuen TOSTs, Fisher z for `tost_correlation`, Wald z for the
  proportion TOSTs, V / W for the Wilcoxon TOSTs; `tost_bootstrap` has no statistic (both equal
  `estimate`).
- `df`: t degrees of freedom (`n - 3` for `tost_correlation`); `NaN` for the proportion, Wilcoxon
  and bootstrap TOSTs.

---

### Group I — Effect Sizes & Bootstrap CIs (`exprs/parametric.py`, `nonparametric.py`, `resampling.py`)

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.cohens_d(x, y, kind="student", mu=0.0)
ps.cohens_d_one_sample(x, mu=0.0)
ps.rank_biserial(x, y, mu=None)
ps.matched_pairs_rank_biserial(x, y, mu=None)
ps.rank_biserial_from_u(u1, n1, n2)
ps.bootstrap_mean_ci(x, n_bootstrap=1000, conf_level=0.95, block_length=0, seed=None, method=None)
ps.bootstrap_ci(x, statistic="mean", n_bootstrap=1000, conf_level=0.95, seed=None, method="iid", block_length=None)
```

**Parameters:**

| Parameter | Type | Values / Notes | Default |
|-----------|------|---------------|---------|
| `kind` (`cohens_d`) | str | `"student"` (pooled-SD), `"welch"` (unequal-variance), `"paired"` (`d_z` on `x - y`, jointly filtered) | `"student"` |
| `mu` | float or None | null value of the mean / location-shift difference | `0.0` (Cohen's d) / `None` (rank-biserial) |
| `method` (0.10.0) | str | `"iid"`, `"stationary"` (geometric blocks, R `boot::tsboot(sim = "geom")`), `"circular"` (fixed blocks wrapping around, `tsboot(sim = "fixed")`), `"moving_block"` (fixed blocks, no wrap-around, Kuensch 1989) — exact strings, anything else raises `ValueError` | `None` (`bootstrap_mean_ci`) / `"iid"` (`bootstrap_ci`) |
| `block_length` | float | With `method`: expected block length `>= 1` for `"stationary"` (may be fractional), integer `>= 1` for `"circular"`/`"moving_block"`, ignored for `"iid"`; required for the block schemes on `bootstrap_ci`. Legacy `bootstrap_mean_ci` without `method`: `0` = IID, `1` = stationary, `>1` = circular block | `0` / `None` |
| `statistic` (`bootstrap_ci`) | str | `"mean"`, `"median"`, `"std"` (sample SD, `n - 1` denominator) — fixed dispatch only, no Python callables | `"mean"` |
| `n_bootstrap` | int | number of bootstrap resamples | `1000` |
| `conf_level` | float | confidence level for the percentile interval | `0.95` |
| `seed` | int or None | RNG seed; omit for non-deterministic resamples | `None` |

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `cohens_d`, `cohens_d_one_sample`, `rank_biserial`, `matched_pairs_rank_biserial`, `rank_biserial_from_u` | `estimate` |
| `bootstrap_mean_ci`, `bootstrap_ci` | `estimate`, `se`, `ci_lower`, `ci_upper`, `conf_level`, `n_bootstrap` |

**Notes:**
- `cohens_d`: `"student"` matches R `effectsize::cohens_d(x, y, pooled_sd = TRUE)`;
  `"welch"` matches `pooled_sd = FALSE`; `"paired"` matches
  `effectsize::cohens_d(x, y, paired = TRUE)`. Returns NaN when the standardiser is zero
  or a sample has fewer than 2 observations.
- `cohens_d_one_sample`: `d = (mean(x) - mu) / sd(x)`, matching
  `effectsize::cohens_d(x, mu = mu)`.
- `rank_biserial` / `matched_pairs_rank_biserial` / `rank_biserial_from_u`: see the sign-
  convention gotcha below. `rank_biserial_from_u` takes a precomputed Mann-Whitney U
  statistic (e.g. `MannWhitneyU().fit(x, y).statistic`) instead of raw samples —
  O(1) instead of O(n1 * n2).
- `bootstrap_mean_ci` / `bootstrap_ci`: both drop non-finite values before resampling;
  `statistic="mean"` on `bootstrap_ci` is bit-identical to
  `bootstrap_mean_ci(block_length=0)` for the same seed (same Rust mean closure).
  Invalid parameters (`n_bootstrap < 2`, `conf_level` outside `(0, 1)`, fewer than 2
  finite observations) degrade to an all-NaN struct, never an exception.
- `method` is new in 0.10.0 and the defaults reproduce earlier releases bit-for-bit: the
  legacy `bootstrap_mean_ci(block_length=0/1/k)` equals `method="iid"` / `"stationary"`
  (length 1) / `"circular"` (length `k`) for the same seed, and
  `bootstrap_ci(statistic="mean", method=m, block_length=l)` equals
  `bootstrap_mean_ci(method=m, block_length=l)`.
- An invalid `method`/`block_length` combination (e.g. `method="circular"` without
  `block_length`, or a fractional length for a fixed-block scheme) raises `ValueError` when
  the expression is built.

#### `MovingBlockBootstrap` resampler class (new in 0.10.0)

A moving (non-circular) block bootstrap next to `StationaryBootstrap` and
`CircularBlockBootstrap` (those two are documented in polars-statistics-regression,
"Bootstrap"; all three share the same interface). Blocks of fixed length start uniformly at
one of the `n - block_length + 1` positions that keep the block inside the series — the
scheme of R `MCS::MCSprocedure(k = block_length)`. `block_length=1` is the IID bootstrap;
values below 1 are treated as 1.

```python
# verify: skip -- PyModel class reference (indented method chaining is illustrative syntax, not valid Python)
MovingBlockBootstrap(block_length: int, seed: int | None = None)
  .sample(data, length=None) -> np.ndarray               # one resampled series
  .samples(data, n_samples, length=None) -> np.ndarray   # shape (n_samples, length)
  .sample_indices(n, length=None) -> np.ndarray          # (0.11.0) int64 positions in [0, n)
  .block_length, .seed                                   # constructor parameters (also in to_dict())
```

`sample_indices` (0.11.0, on all three bootstrap classes) returns the resampled positions
instead of values, so several aligned columns or DataFrame rows can be resampled with the
same blocks (`df[idx]`). It shares the random stream with `sample` / `samples` (each call
advances it): with the same seed, `sample(data, length)` equals
`data[sample_indices(len(data), length)]`.

---

### Group J — Time-series Diagnostics (`exprs/timeseries.py`, new in 0.10.0)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.acf(x, max_lag=None)
ps.pacf(x, max_lag=None)
ps.ljung_box(x, lag=1, fitdf=0)
ps.box_pierce(x, lag=1, fitdf=0)
ps.durbin_watson_test(residuals, *x, alternative="greater", exact=None, with_intercept=True)
```

| Function | R reference | Output fields |
|----------|-------------|---------------|
| `acf` | `acf(x, lag.max = max_lag, plot = FALSE)` | `lags` (list[u32], `0..=max_lag`), `values` (list[f64], `values[0] == 1`), `conf_bound` (`qnorm(0.975) / sqrt(n)`, the band of `plot.acf`), `n` |
| `pacf` | `pacf(x, lag.max = max_lag, plot = FALSE)` | same fields, lags `1..=max_lag` (no lag 0, as R) |
| `ljung_box` | `Box.test(type = "Ljung-Box", lag, fitdf)` | `statistic`, `df`, `p_value` |
| `box_pierce` | `Box.test(type = "Box-Pierce", lag, fitdf)` | `statistic`, `df`, `p_value` |
| `durbin_watson_test` | `lmtest::dwtest` | `statistic`, `p_value` |

Notes:
- The series is taken in row order — sort by time first. Inside `group_by(...).agg(...)` each
  group is one series.
- `max_lag=None` uses R's default `floor(10 * log10(n))`, capped at `n - 1`.
- `fitdf` is subtracted from the degrees of freedom (`df = lag - fitdf`), e.g. `p + q` when
  testing ARMA(p, q) residuals. `lag < 1` or not `0 <= fitdf < lag` raises `ValueError`;
  `lag >= n` gives NaN.
- `durbin_watson_test` takes the OLS residuals first, then the regressor columns of the
  model that produced them (without the intercept column when `with_intercept=True`): the
  exact p-value depends on the design. `alternative="greater"` (dwtest's default) tests for
  positive autocorrelation. `exact=None` is exact (Imhof's method) when `n < 100`, as dwtest.
- Non-finite values are dropped first, which closes gaps in the series.

---

### Group K — Forecast Comparison (`exprs/forecast.py`)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.diebold_mariano(e1, e2, loss="squared", horizon=1, alternative="two-sided", varestimator="acf")
ps.clark_west(e1, e2, horizon=1)
ps.permutation_t_test(x, y, alternative="two-sided", n_permutations=999, seed=None)
ps.spa_test(benchmark, *models, n_bootstrap=999, block_length=5.0, seed=None)
ps.mspe_adjusted(benchmark, *models, n_bootstrap=999, block_length=5.0, seed=None)
ps.model_confidence_set(*models, alpha=0.1, statistic="range", n_bootstrap=999,
                        block_length=5.0, seed=None, bootstrap_method="stationary")
```

`diebold_mariano` and `clark_west` take forecast **errors**; `spa_test` and
`model_confidence_set` take per-period **losses** (e.g. squared errors), one column per model.
`clark_west`'s `e1` is the restricted (smaller, nested) model.

**Output struct fields:**

| Function | Fields |
|----------|--------|
| `diebold_mariano`, `permutation_t_test` | `statistic`, `p_value` |
| `clark_west` | `statistic`, `p_value` (one-sided, `P(Z > statistic)`), `p_value_two_sided` (0.11.0, `2 * P(Z > \|statistic\|)`) |
| `spa_test`, `mspe_adjusted` | `statistic`, `p_value_consistent`, `p_value_upper`, `best_model_idx` (u32, 0-based index into `*models`), `p_value_lower` |
| `model_confidence_set` | `included_models` (list[u32]), `mcs_p_value`, `mcs_p_values` (list[f64]), `elimination_order` (list[u32]), `eliminated_models` (list[u32]), `step_p_values` (list[f64]) |

Notes:
- **SPA** (Hansen 2005): `statistic` is the studentized `max(sqrt(n) * mean(d_k) / omega_k, 0)`;
  `p_value_lower`, `p_value_consistent`, `p_value_upper` are SPA_l, SPA_c, SPA_u, so
  `p_value_lower <= p_value_consistent <= p_value_upper`. Report `p_value_consistent`.
  `p_value_lower` is new in 0.10.0 (last field). `n_bootstrap=0`, fewer than 2 observations
  or `block_length <= 0` give NaN.
- **MCS** (Hansen, Lunde & Nason 2011, as R `MCS::MCSprocedure`): model indices are positions
  in `*models` (0-based). `mcs_p_values[i]` is model `i`'s MCS p-value (R's `MCS p-Value`
  column; the best model has 1) and model `i` is in the set iff `mcs_p_values[i] >= alpha`.
  `elimination_order` lists models worst first, best last (R's `elimination.order`).
  `mcs_p_values` and `elimination_order` are new in 0.10.0.
  `eliminated_models` (0.11.0) are the removed models in elimination order (a prefix of
  `elimination_order`). `step_p_values` (0.11.0) are the raw p-values of the tested steps
  (R's per-step column), entry `k` for `elimination_order[k]`; the list stops at the first
  step that is not eliminated, and `mcs_p_values[elimination_order[k]]` is
  `max(step_p_values[:k + 1])`.
- `statistic="range"` is R's `T_R`, `"max"` is `T_max`.
- `bootstrap_method` (0.10.0): `"stationary"` (default, expected block length
  `block_length`; reproduces earlier releases), `"moving_block"`, `"circular"`, `"iid"`.
  `"moving_block"` with an integer `block_length=k` reproduces R
  `MCS::MCSprocedure(k = k)`. An unknown method, or a non-integer `block_length` for
  `"moving_block"`/`"circular"`, raises `ValueError`.

---

### Group L — Survival Analysis (`exprs/survival.py`, new in 0.11.0)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.kaplan_meier(time, event, conf_type="log", conf_level=0.95)
ps.log_rank(time, event, group)
```

| Function | R reference | Output fields |
|----------|-------------|---------------|
| `kaplan_meier` | `survfit(Surv(time, event) ~ 1, conf.type, conf.int)` | parallel lists, one entry per distinct time: `time`, `n_risk`, `n_event`, `n_censor` (list[u32]), `survival`, `std_err`, `ci_lower`, `ci_upper` (list[f64]); then `n` (u32) and `std_err_log` (list[f64], SE of `log S(t)`, R `fit$std.err`) |
| `log_rank` | `survdiff(Surv(time, event) ~ group)` | `statistic` (chi-squared), `df`, `p_value`, then per-group parallel lists `groups` (list[str], sorted labels), `n` (list[u32]), `observed`, `expected` (list[f64]) |

Notes:
- `event` is boolean or 1 (event) / 0 (right-censored); any other value raises
  `ComputeError` at evaluation. Rows with a null or non-finite time, a null event (or a
  null group for `log_rank`) are dropped.
- `conf_type`: `"log"` (R's default), `"log-log"` or `"plain"`. `std_err` is the SE of
  `S(t)` (R `summary(fit)$std.err`); the intervals use `std_err_log`. Once `S(t) = 0` the
  bounds and `std_err` are NaN.
- `log_rank` casts the group to String and orders groups by sorted label (`"10"` before
  `"2"`). `df` counts groups with a positive expected count, minus one. Fewer than 2 groups
  give NaN statistics and empty lists.
- Both work in `group_by(...).agg(...)` (one curve / test per group); `kaplan_meier` also
  works in `over` (the group's curve on every row). For covariate-adjusted survival use
  Cox PH (`ps.coxph`, `CoxPH`) or AFT (`ps.aft`, `AFT`) — see the survival section of
  polars-statistics-regression.

### Group M — Model Evaluation (`exprs/evaluation.py`, new in 0.14.0)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.auc(y_true, y_score, pos_label=None, weights=None)
ps.brier_score(y_true, y_prob, pos_label=None, weights=None)
ps.log_loss(y_true, y_prob, pos_label=None)
ps.roc_curve(y_true, y_score, pos_label=None, drop_intermediate=True)
ps.pr_curve(y_true, y_score, pos_label=None)
ps.calibration_curve(y_true, y_prob, n_bins=10, conf_level=0.95, pos_label=None)
ps.auc_null_quantile(n_pos, n_neg, prob=0.95)        # elementwise
ps.auc_null_p_value(auc, n_pos, n_neg)               # elementwise
ps.confusion_matrix(y_true, y_pred)
ps.classification_metrics(y_true, y_pred, average="macro", pos_label=None, zero_division=0.0)
ps.regression_metrics(y_true, y_pred)
ps.ndcg_at_k(relevance, score, k=10)
ps.ranking_metrics(query, relevance, score, k=10, min_relevance=None, include_no_feedback=False)
ps.concordance(y, pred, weights=None)
ps.rcorr_cens(time, event, pred)
ps.lrm_stats(y, lp, df, weights=None)
ps.val_prob(y, prob)
ps.gini_md(x)
ps.effective_sample_size(freq)
ps.r2_measures(lr, p, n, ess=None)                   # elementwise
ps.nagelkerke_r2(lr, null_deviance, n)               # elementwise
```

| Function | Reference | Output |
|----------|-----------|--------|
| `auc` | sklearn `roc_auc_score`, pROC; weighted: `Hmisc::somers2` | `auc`, `dxy`, `n_pos`, `n_neg` (u32), `p_value` (exact one-sided vs a random classifier; NaN with weights) |
| `brier_score` / `log_loss` | sklearn `brier_score_loss` (weighted: rms Brier) / `log_loss` | Float64 |
| `roc_curve` | sklearn `roc_curve` (`drop_intermediate=False`: `pROC::coords`) | parallel lists `thresholds`, `fpr`, `tpr`; first point (0, 0) at `+inf` |
| `pr_curve` | sklearn `precision_recall_curve` | parallel lists `thresholds`, `precision`, `recall`; the end point (1, 0) has threshold `+inf` |
| `calibration_curve` | sklearn `calibration_curve(strategy="uniform")` + Wilson CI | lists `bin`, `mean_pred`, `frac_pos`, `n`, `ci_lower`, `ci_upper` (non-empty bins) |
| `auc_null_quantile` / `auc_null_p_value` | R `qwilcox` / `pwilcox` scaled by `n_pos n_neg` | Float64 |
| `confusion_matrix` | sklearn `confusion_matrix` | `labels` (list[str], sorted), `counts` (list[list[u64]], rows = true) |
| `classification_metrics` | sklearn, yardstick | `n`, `accuracy`, `precision`, `recall`, `f1`, `specificity`, `balanced_accuracy`, `mcc`, `cohen_kappa` |
| `regression_metrics` | sklearn, yardstick | `n`, `mae`, `mse`, `rmse`, `mape`, `smape` (fractions), `median_ae`, `r2`, `explained_variance`, `max_error` |
| `ndcg_at_k` / `ranking_metrics` | sklearn `ndcg_score` / evidently | Float64 / `n_queries`, `ndcg`, `map`, `mrr`, `precision`, `recall`, `hit_rate` |
| `concordance` | `survival::concordancefit` | `c`, `dxy`, `gamma`, `tau_a`, pair counts (`concordant`, `discordant`, `tied_x`, `tied_y`, `tied_xy`), `n` |
| `rcorr_cens` | `Hmisc::rcorr.cens` | `c`, `dxy`, `sd`, `n`, `missing`, `uncensored`, `relevant_pairs`, `concordant`, `uncertain` |
| `lrm_stats` | `rms::lrm` stats | `obs`, `sum_weights`, `model_lr`, `df`, `p_value`, `c`, `dxy`, `gamma`, `tau_a`, `r2` (Nagelkerke), `r2_n`, `r2_adj`, `r2_ess`, `r2_adj_ess`, `effective_sample_size`, `brier`, `g`, `gr`, `gp` |
| `val_prob` | `rms::val.prob` | `dxy`, `c`, `r2`, `d`, `d_chisq`, `d_p`, `u`, `u_chisq`, `u_p`, `q`, `brier`, `intercept`, `slope`, `emax`, `e90`, `eavg`, `s_z`, `s_p`, `n` |

Notes:
- Outcome first, prediction second (`auc(y_true, y_score)`); `rcorr_cens(time, event, pred)`
  follows `kaplan_meier`, and its `pred` is "larger = longer survival" (pass `-lp` for Cox).
- Binary labels are boolean or 0 / 1; for other encodings pass `pos_label=` (the column is
  compared with it). Class labels for the metric suites: integers / booleans compare
  numerically, anything else as strings; `average="binary"` needs `pos_label` for string
  labels (numeric default 1).
- One name per quantity: there is no `somers2` (use `auc(..., weights=)` or `concordance`)
  and one `brier_score` (unweighted sklearn, weighted rms).
- Degenerate groups (one class, no rows) give NaN / empty lists instead of raising, so
  `group_by("model").agg(...)` never fails on one bad group; out-of-range probabilities
  and labels other than 0 / 1 raise `ComputeError`. Null labels and null / NaN scores are
  dropped.

Key keyword arguments:

| kwarg | Functions | Meaning |
|-------|-----------|---------|
| `pos_label` | binary scores, curves; `classification_metrics` | the positive class (`y == pos_label`, every other non-null value is negative); for `classification_metrics` only used with `average="binary"` |
| `average` | `classification_metrics` | `"binary"` (the `pos_label` class, at most two classes), `"macro"` (default, unweighted class mean), `"micro"` (pooled one-vs-rest counts), `"weighted"` (by true class count, yardstick `macro_weighted`); `accuracy`, `balanced_accuracy`, `mcc`, `cohen_kappa` ignore it |
| `zero_division` | `classification_metrics` | value used for a 0/0 precision or recall (sklearn's `zero_division`) |
| `drop_intermediate` | `roc_curve` | `True` (default) drops collinear points like sklearn; `False` keeps every threshold (`pROC::coords(roc, "all")`) |
| `n_bins`, `conf_level` | `calibration_curve` | uniform bins on [0, 1]; Wilson interval level per bin; empty bins are omitted |
| `weights` | `auc`, `brier_score`, `concordance`, `lrm_stats` | case weights; weighted `auc` is `Hmisc::somers2` and its `p_value` is NaN, weighted `brier_score` is the rms `Brier` |
| `k`, `min_relevance`, `include_no_feedback` | `ndcg_at_k`, `ranking_metrics` | cut-off; an item is relevant when `relevance >= min_relevance` (default `> 0`); keep queries with no relevant item in the averages |

Not available in 0.14.0:
- **Partial AUC** (pROC `partial.auc`, sklearn `max_fpr`) — compute it from `roc_curve`.
- `calibration_curve` / `val_prob` only *measure* calibration; to *recalibrate* scores use
  `IsotonicCalibrator` / `PlattCalibrator` and `ps.calibrate` (Group O).
- Fitting the classifier itself (logistic, ordinal, multinomial) lives in
  polars-statistics-regression; feed its predictions to these functions.

---

### Group N — Data Drift (`exprs/drift.py`, new in 0.14.0)

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.psi(reference, current=None, *, is_reference=None, binning="auto", n_bins=10,
       zero_fill="evidently", categorical=None, proportions=False)
ps.kl_divergence(reference, current=None, *, ..., zero_fill="evidently", base=None)
ps.jensen_shannon(reference, current=None, *, ..., base=None)
ps.hellinger(reference, current=None, *, ...)
ps.binned_proportions(reference, current=None, *, is_reference=None, binning="auto", n_bins=10)
ps.tvd_test(reference, current=None, *, is_reference=None, n_permutations=1000, seed=None)
ps.drift_z_test(reference, current=None, *, is_reference=None, alternative="two-sided")
ps.chisq_drift(reference, current=None, *, is_reference=None)
ps.g_drift(reference, current=None, *, is_reference=None)
ps.column_drift(reference, current=None, *, is_reference=None, test=None, threshold=None,
                binning="auto", n_bins=10, zero_fill="evidently", n_permutations=1000, seed=None)
ps.dataset_drift(drifted, drift_share=0.5)
ps.drift_report(reference_df, current_df, columns=None, *, test=None, ...)  # -> DataFrame
ps.energy_distance_1d(reference, current=None, *, is_reference=None)
ps.empirical_mmd_bandwidth(reference)
```

| Function | Reference | Output |
|----------|-----------|--------|
| `psi` / `kl_divergence` / `jensen_shannon` / `hellinger` | philentropy on evidently's bins; scipy `jensenshannon` | `statistic`, `divergence` (JSD for `jensen_shannon`, else NaN), `n_bins`, `n_reference`, `n_current` |
| `binned_proportions` | evidently `get_binned_data` | parallel lists `labels` (categories; empty for histogram bins), `reference`, `current` |
| `tvd_test` | permutation test on `0.5 sum|p - q|` | `statistic`, `p_value`, `n_categories`, `n_permutations`, `n_reference`, `n_current` |
| `drift_z_test` | R `prop.test(correct = FALSE)` | `statistic` (z), `p_value`, `estimate_reference`, `estimate_current`, `n_categories`, `n_reference`, `n_current` |
| `chisq_drift` / `g_drift` | scipy `chisquare` / `power_divergence` (expected = reference proportions) | `statistic`, `df`, `p_value`, lists `categories`, `expected`, `residuals` |
| `column_drift` | evidently's 18 stattests + default rule | `test` (the test used), `score`, `threshold`, `drifted` |
| `dataset_drift` | evidently `DatasetDriftMetric` | `n_columns`, `n_drifted`, `share_drifted`, `dataset_drift` |

Notes:
- Reference first, current second. Different lengths: two null-padded columns, or one value
  column plus `is_reference=<bool mask>` (long form; works per group after an unpivot).
- String columns are labels, numeric / boolean columns numbers. Categorical / Enum columns
  need `categorical=True` (cast to String) — without it the plugin call fails.
  `drift_report` sets it per column.
- `binning`: `"auto"` (evidently: Sturges when the reference has > 20 distinct values, else
  one bin per value), `"sturges"`, `"quantile"` (`n_bins` reference-quantile bins, the
  credit-scoring PSI convention), `"categorical"`.
- `column_drift(test=None)` picks evidently's default (numeric, reference <= 1000 rows:
  `ks` / `chisquare` / `z` by number of distinct values; larger: `wasserstein` /
  `jensenshannon`; labels: `chisquare` / `z` / `jensenshannon`) and returns its name.
  p-value tests drift when `score < threshold`, distances when `score >= threshold`.
- Empty samples give NaN and a null `drifted`, never an exception.

---

### Group O — Model Monitoring (`exprs/monitoring.py`, `exprs/embedding.py`, new in 0.14.0)

Fit a reference once with a class, then pass it as `model=` (the object or its
`to_dict()`); the fitted numbers travel into the plugin, so `group_by("chunk")` scores
every chunk against one reference.

```python
# verify: skip -- function signature reference (not runnable Python; no DataFrame context)
ps.IsotonicCalibrator().fit(scores, labels)   # .calibrate, .x, .y, from_parts / from_dict
ps.PlattCalibrator().fit(scores, labels)      # .calibrate, .a, .b
ps.PCA(scale=False).fit(X)                    # .transform/.reconstruct/.reconstruction_error(X, n_components)
ps.ReconstructionDrift(n_components=None, scale=True, impute_nan=True).fit(reference)
                                              # .row_errors, .chunk_error, .thresholds
ps.CBPE(calibration="isotonic", threshold=0.5).fit(scores, labels, predictions=None)
                                              # .estimate(scores), .realized(scores, labels)
ps.calibrate(scores, model)                                   # Float64 per row
ps.pca_transform(columns, model, n_components=None)           # List(f64) per row
ps.pca_reconstruct(columns, model, n_components=None)         # List(f64) per row
ps.pca_reconstruction_error(columns, model, n_components=None)
ps.reconstruction_error(columns, model)                       # per chunk (agg)
ps.reconstruction_row_errors(columns, model)                  # per row
ps.threshold_band(values, method="std", lower=3.0, upper=3.0, *, clamp_lower=None,
                  clamp_upper=None, override_with_none=False) # per chunk set (agg)
ps.threshold_alert(value, lower=None, upper=None)             # pure Polars bool
ps.cbpe_estimate(scores, model, predictions=None)             # per chunk (agg)
ps.realized_performance(scores, labels, predictions=None, *, threshold=0.5)
ps.embedding_distance_drift(reference, current=None, *, is_reference=None,
                            metric="euclidean", threshold=0.2, ...)   # or threshold="bootstrap"
ps.embedding_ratio_drift(..., component_test="wasserstein", component_threshold=None, threshold=0.2)
ps.embedding_mmd_drift(..., threshold=0.015, ...)             # or threshold="bootstrap"
ps.embedding_mmd_bandwidth(reference, current=None, *, is_reference=None)
```

| Function | Reference | Output |
|----------|-----------|--------|
| `calibrate` | sklearn `IsotonicRegression` / `_sigmoid_calibration` | Float64 per row |
| `reconstruction_error` | NannyML `DataReconstructionDriftCalculator` | `n`, `value`, `std`, `sampling_error`, `lower_confidence`, `upper_confidence` |
| `threshold_band` | NannyML thresholds (population sd) | `lower`, `upper` (null = no bound) |
| `cbpe_estimate` | NannyML 0.13.1 `CBPE` | flat: `n` + `<metric>_value`, `_sampling_error`, `_lower_confidence`, `_upper_confidence` for roc_auc, f1, precision, recall, specificity, accuracy, true/false positive/negative |
| `realized_performance` | NannyML realized metrics | `n` + the 10 metrics |
| `embedding_*_drift` | evidently `embeddings_drift` (R-validated) | `method`, `score`, `threshold`, `drifted` |

Notes:
- Matrices (PCA, reconstruction, embeddings): a list of numeric columns in the fitted order,
  or one `List(f64)` / `Array(f64, d)` column.
- NannyML's alert bands: `threshold_band` over the reference chunk values; for CBPE pass
  `clamp_lower=0.0, clamp_upper=1.0`, for reconstruction drift use
  `ReconstructionDrift.thresholds` (= `clamp_lower=0.0, override_with_none=True`).
- Embedding samples use the drift layouts (two columns or `is_reference=`); rows with a
  missing / NaN value are dropped. Empty chunks give NaN and a null `n` / `drifted`.

---

### Group H — PyModel Test Classes

These parallel the expression functions but operate on NumPy arrays directly.
They are stateful (fitted results stored on the object) and follow sklearn-style
`.fit(x, y)` interface. Import from the top-level package:

```python
from polars_statistics import (
    TTestInd, TTestPaired, BrownForsythe, YuenTest,
    MannWhitneyU, WilcoxonSignedRank, KruskalWallis, BrunnerMunzel,
    ShapiroWilk, DAgostino,
)
```

**TTestInd**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
TTestInd(alternative="two-sided", equal_var=False, mu=0.0, conf_level=0.95)
  .fit(x, y) -> TTestInd
  .statistic, .p_value, .df, .conf_int, .mean_x, .mean_y, .null_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**TTestPaired**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
TTestPaired(alternative="two-sided", mu=0.0, conf_level=0.95)
  .fit(x, y) -> TTestPaired
  .statistic, .p_value, .df, .conf_int, .mean_x, .mean_y, .null_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**BrownForsythe**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
BrownForsythe()
  .fit(x, y) -> BrownForsythe
  .statistic, .p_value, .df1, .df2   # df1 = k - 1, df2 = N - k (df1/df2 since 0.11.0)
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**YuenTest**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
YuenTest(trim=0.2, alternative="two-sided", conf_level=0.95)
  .fit(x, y) -> YuenTest
  .statistic, .p_value, .df, .diff, .trimmed_mean_x, .trimmed_mean_y, .conf_int
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**MannWhitneyU**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
MannWhitneyU(alternative="two-sided", continuity_correction=True, exact=False, conf_level=None, mu=None)
  .fit(x, y) -> MannWhitneyU
  .statistic, .p_value, .estimate, .conf_int, .null_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**WilcoxonSignedRank**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
WilcoxonSignedRank(alternative="two-sided", continuity_correction=True, exact=False, conf_level=None, mu=None)
  .fit(x, y) -> WilcoxonSignedRank
  .statistic, .p_value, .estimate, .conf_int, .null_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**KruskalWallis**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
KruskalWallis()
  .fit(*groups) -> KruskalWallis    # varargs: one numpy array per group
  .statistic, .p_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**BrunnerMunzel**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
BrunnerMunzel(alternative="two-sided", alpha=None)
  .fit(x, y) -> BrunnerMunzel
  .statistic, .p_value, .df, .estimate, .conf_int
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**ShapiroWilk**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
ShapiroWilk()
  .fit(x) -> ShapiroWilk    # single array argument, not two
  .statistic, .p_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

**DAgostino**
```python
# verify: skip -- PyModel reference (indented method chaining is illustrative syntax, not valid Python)
DAgostino()
  .fit(x) -> DAgostino      # single array argument
  .statistic, .p_value
  .is_fitted() -> bool
  .summary() -> str
  .to_dict() -> dict
```

All PyModel classes raise `PyRuntimeError("Model not fitted")` if you access a fitted
property before calling `.fit()`. Guard with `model.is_fitted()` in conditional paths.

---

## Worked Examples

### Example 1: Independent t-test (expression API)

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "control": rng.normal(0.0, 1.0, 30).tolist(),
    "treatment": rng.normal(0.5, 1.0, 30).tolist(),
})

# Whole-frame Welch's t-test (default equal_var=False)
result = df.select(ps.ttest_ind("control", "treatment").alias("t"))
print(result.unnest("t"))  # statistic, p_value

# Per-group t-test with group_by
df2 = pl.DataFrame({
    "cohort": ["A"] * 30 + ["B"] * 30,
    "control": rng.normal(0.0, 1.0, 60).tolist(),
    "treatment": rng.normal(0.5, 1.0, 60).tolist(),
})
per_group = df2.group_by("cohort").agg(
    ps.ttest_ind("control", "treatment").alias("t")
)
ps.unnest(per_group, "t")   # statistic, p_value per cohort
```

### Example 2: Mann-Whitney U (nonparametric two-sample)

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(0)
df = pl.DataFrame({
    "before": rng.exponential(1.0, 25).tolist(),
    "after": rng.exponential(1.5, 25).tolist(),
})

# With Hodges-Lehmann confidence interval
result = df.select(
    ps.mann_whitney_u("before", "after", alternative="less", conf_level=0.95).alias("mwu")
).unnest("mwu")
print(result)  # statistic, p_value, estimate, ci_lower, ci_upper

row = result.row(0, named=True)
assert row["ci_lower"] <= row["estimate"] <= row["ci_upper"]
```

### Example 3: Normality test (Shapiro-Wilk)

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(7)
df = pl.DataFrame({
    "normal_data": rng.normal(0, 1, 50).tolist(),
    "skewed_data": rng.exponential(1, 50).tolist(),
})

print("Normal data:", df.select(ps.shapiro_wilk("normal_data").alias("w")))
print("Skewed data:", df.select(ps.shapiro_wilk("skewed_data").alias("w")))
# Low p_value on skewed_data -> reject normality
```

### Example 4: Pearson correlation and ICC

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(99)
n = 40
df = pl.DataFrame({
    "x": rng.normal(0, 1, n).tolist(),
    "y": (rng.normal(0, 1, n) + rng.normal(0, 0.5, n)).tolist(),
})

# Pearson with CI
corr = df.select(ps.pearson("x", "y").alias("r"))
print(corr.unnest("r"))  # estimate, statistic, p_value, ci_lower, ci_upper, n

# ICC: pass each rater as a separate positional column argument (rows = subjects)
ratings = pl.DataFrame({
    "rater1": rng.normal(5, 1, 20).tolist(),
    "rater2": (rng.normal(5, 1, 20) + rng.normal(0, 0.3, 20)).tolist(),
    "rater3": (rng.normal(5, 1, 20) + rng.normal(0, 0.3, 20)).tolist(),
})
icc_result = ratings.select(ps.icc("rater1", "rater2", "rater3", icc_type="icc2").alias("icc"))
print(icc_result.unnest("icc"))
# Fields: icc, f_value, df1, df2, p_value, ci_lower, ci_upper, n_subjects, n_raters
```

### Example 5: Chi-square test (categorical)

```python
import polars as pl
import polars_statistics as ps

# 2x2 contingency table flattened row-major: [[10, 20], [30, 40]]
df = pl.DataFrame({"counts": [10, 20, 30, 40]})
result = df.select(ps.chisq_test("counts", n_rows=2, n_cols=2).alias("chi"))
print(result.unnest("chi"))  # statistic, p_value, df, n, expected, residuals
cells = result["chi"].struct.field("residuals")[0].to_list()  # Pearson residual per cell
assert len(cells) == 2 and len(cells[0]) == 2

# Fisher's exact test for small cell counts (scalar API, no DataFrame needed)
result_fe = pl.select(ps.fisher_exact(10, 2, 3, 15, alternative="two-sided").alias("fe"))
print(result_fe.unnest("fe"))
```

### Example 6: MMD distribution comparison

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "sample_a": rng.normal(0, 1, 50).tolist(),
    "sample_b": rng.normal(1, 1, 50).tolist(),   # shifted mean
})

result = df.select(
    ps.mmd_test("sample_a", "sample_b", n_permutations=999, seed=42).alias("mmd")
)
print(result.unnest("mmd"))  # statistic, p_value, bandwidth (median heuristic)
# Low p_value -> distributions differ

# Fixed kernel bandwidth instead of the median heuristic (0.10.0)
fixed = df.select(ps.mmd_test("sample_a", "sample_b", seed=42, bandwidth=0.5).alias("mmd"))
assert fixed["mmd"].struct.field("bandwidth")[0] == 0.5

# Other kernels (0.11.0); linear/polynomial have no bandwidth (NaN)
lap = df.select(ps.mmd_test("sample_a", "sample_b", seed=42, kernel="laplacian").alias("m"))
poly = df.select(
    ps.mmd_test("sample_a", "sample_b", seed=42, kernel="polynomial", degree=3).alias("m")
)

# Wasserstein distance and its permutation test (0.11.0)
w = df.select(ps.wasserstein_test("sample_a", "sample_b", seed=42).alias("w")).unnest("w")
print(w)  # distance, distance_normed, p_value
```

### Example 6b: Multivariate MMD

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(1)
df = pl.DataFrame({
    "x1": rng.normal(0, 1, 40).tolist(), "x2": rng.normal(0, 1, 40).tolist(),
    "y1": rng.normal(0.8, 1, 40).tolist(), "y2": rng.normal(0, 1, 40).tolist(),
})
res = df.select(
    ps.mmd_test_nd(["x1", "x2"], ["y1", "y2"], n_permutations=199, seed=7).alias("r")
).unnest("r")
print(res)  # statistic, p_value, bandwidth (median euclidean distance of pooled rows)
```

### Example 7: TOST equivalence test

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(10)
df = pl.DataFrame({
    "old_process": rng.normal(100.0, 2.0, 40).tolist(),
    "new_process": rng.normal(100.2, 2.0, 40).tolist(),  # nearly identical
})

# Claim equivalence within plus/minus 1.0 raw units
result = df.select(
    ps.tost_t_test_two_sample(
        "old_process", "new_process",
        bounds_type="raw",
        lower=-1.0, upper=1.0,
        alpha=0.05,
    ).alias("tost")
)
print(result.unnest("tost"))
# equivalent=True when both one-sided tests pass at alpha=0.05
```

### Example 8: PyModel t-test (imperative API)

```python
import numpy as np
from polars_statistics import TTestInd

rng = np.random.default_rng(42)
x = rng.normal(0.0, 1.0, 30)
y = rng.normal(0.5, 1.0, 30)

m = TTestInd(alternative="two-sided", equal_var=False).fit(x, y)
print(m.summary())
print(f"statistic={m.statistic:.4f}, p={m.p_value:.4f}")
print(m.to_dict())
```

### Example 9: Effect sizes, Jarque-Bera and a bootstrap CI

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "control": rng.normal(0.0, 1.0, 30).tolist(),
    "treatment": rng.normal(0.5, 1.0, 30).tolist(),
})

# Cohen's d: negative because treatment tends to be larger than control
d = df.select(ps.cohens_d("control", "treatment").alias("d"))
assert d.unnest("d")["estimate"][0] < 0.0

# Rank-biserial effect size for the same comparison (opposite sign convention vs
# R's effectsize::rank_biserial -- positive here means treatment tends to be larger)
rb = df.select(ps.rank_biserial("control", "treatment").alias("rb"))
print(rb.unnest("rb"))

# Jarque-Bera normality test on the control sample
jb = df.select(ps.jarque_bera("control").alias("jb"))
print(jb.unnest("jb"))  # statistic, p_value, skewness, kurtosis, n

# Bootstrap confidence interval for the control mean (reproducible via seed)
bc = df.select(ps.bootstrap_mean_ci("control", seed=42).alias("bc"))
print(bc.unnest("bc"))  # estimate, se, ci_lower, ci_upper, conf_level, n_bootstrap

# Conditional (R fisher.test) odds ratio for a 2x2 table
fe = pl.select(ps.fisher_exact_conditional(18, 7, 9, 16).alias("fe"))
print(fe.unnest("fe"))  # statistic, p_value, ci_lower, ci_upper
```

### Example 10: One-sample t-test and distribution tests (0.10.0)

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "x": [0.3, 1.1, 0.8, 1.9, 1.2, 2.4, 1.8, 2.9, 2.2, 3.1, 2.6, 3.4],
    "y": [1.0, 1.8, 2.1, 1.6, 2.4, 2.9, 3.3, 2.7, 3.8, 3.5, 4.1, 3.9],
    "z": [0.5, 0.7, 0.2, -0.3, -0.6, -0.4, 0.1, -0.2, 0.3, 0.6, -0.1, 0.0],
})

# One-sample t-test of H0: mean(x) == 1 (R t.test(x, mu = 1))
t1 = df.select(ps.ttest_1samp("x", mu=1.0).alias("t")).unnest("t")
print(t1)  # statistic, df, p_value, estimate, ci_lower, ci_upper, cohens_d
row = t1.row(0, named=True)
assert round(row["statistic"], 4) == 3.4798 and row["df"] == 11.0
assert round(row["p_value"], 4) == 0.0051

# One-sided: the interval gets an infinite upper bound
t1g = df.select(ps.ttest_1samp("x", mu=1.0, alternative="greater").alias("t")).unnest("t")
assert t1g["ci_upper"][0] == float("inf")

# Same distribution? Two-sample KS (exact for small n, as R ks.test)
ks = df.select(ps.ks_test_2sample("x", "y").alias("ks")).unnest("ks")
print(ks)  # statistic=0.3333, p_value=0.4947, exact=True

# Cramer-von Mises and Epps-Singleton
print(df.select(ps.cvm_test_2sample("x", "y").alias("cvm")).unnest("cvm"))      # statistic, p_value, exact
print(df.select(ps.epps_singleton_test("x", "y").alias("es")).unnest("es"))     # statistic, p_value, df

# k-sample Anderson-Darling: each sample in its own column
ad = df.select(ps.ad_test_ksamp("x", "y", "z").alias("ad")).unnest("ad")
print(ad)  # ad, statistic, p_value
assert ad["p_value"][0] < 0.001
```

### Example 11: Autocorrelation diagnostics for regression residuals (0.10.0)

```python
import numpy as np
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "t": [float(i) for i in range(1, 13)],
    "e": [0.5, 0.7, 0.2, -0.3, -0.6, -0.4, 0.1, -0.2, 0.3, 0.6, -0.1, 0.0],  # residuals, time order
})

# ACF / PACF with R's white-noise band
acf = df.select(ps.acf("e", max_lag=3).alias("acf")).unnest("acf")
print(acf)  # lags=[0, 1, 2, 3], values (values[0] == 1), conf_bound, n

# Portmanteau tests (R Box.test); fitdf = number of fitted ARMA parameters
lb = df.select(ps.ljung_box("e", lag=3).alias("lb")).unnest("lb")
bp = df.select(ps.box_pierce("e", lag=3, fitdf=1).alias("bp")).unnest("bp")
assert lb["df"][0] == 3.0 and bp["df"][0] == 2.0

# Durbin-Watson needs the regressors that produced the residuals ("t" here):
dw = df.select(ps.durbin_watson_test("e", "t").alias("dw")).unnest("dw")
print(dw)  # statistic=0.9737, p_value=0.0073 -> positive autocorrelation
assert round(dw["statistic"][0], 4) == 0.9737

# Per-series diagnostics: one series per group, rows in time order
panel = pl.DataFrame({
    "id": ["a"] * 12 + ["b"] * 12,
    "e": df["e"].to_list() + np.random.default_rng(0).normal(size=12).tolist(),
})
print(panel.group_by("id", maintain_order=True).agg(ps.ljung_box("e", lag=2).alias("lb")))
```

### Example 12: Block bootstrap CIs for dependent data (0.10.0)

```python
import numpy as np
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({"x": [0.3, 1.1, 0.8, 1.9, 1.2, 2.4, 1.8, 2.9, 2.2, 3.1, 2.6, 3.4]})

# Moving-block bootstrap CI for the mean, block length 3
mb = df.select(
    ps.bootstrap_mean_ci("x", method="moving_block", block_length=3, seed=1).alias("bc")
).unnest("bc")
print(mb)  # estimate, se, ci_lower, ci_upper, conf_level, n_bootstrap

# Median with a circular block bootstrap (block_length is required for block schemes)
md = df.select(
    ps.bootstrap_ci("x", statistic="median", method="circular", block_length=3, seed=1).alias("bc")
).unnest("bc")
print(md)

# Legacy block_length-only call == explicit method for the same seed
legacy = df.select(ps.bootstrap_mean_ci("x", block_length=3, seed=1)).item()
explicit = df.select(ps.bootstrap_mean_ci("x", method="circular", block_length=3, seed=1)).item()
assert legacy == explicit

# Raw resamples for a custom statistic
mbb = ps.MovingBlockBootstrap(3, seed=7)
draws = mbb.samples(df["x"].to_numpy(), n_samples=500)   # shape (500, 12)
boot_iqr = np.subtract(*np.percentile(draws, [75, 25], axis=1))
print(np.percentile(boot_iqr, [2.5, 97.5]))

# Resample whole rows with the same blocks (0.11.0): indices instead of values
idx = ps.MovingBlockBootstrap(3, seed=7).sample_indices(df.height)
print(df[idx])   # rows stay intact; idx is an int64 array in [0, df.height)
```

### Example 13: Forecast comparison — SPA and Model Confidence Set

```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(3)
n = 100
# Per-period losses (squared errors), one column per model
losses = pl.DataFrame({
    "bench": rng.normal(1.0, 0.5, n) ** 2,
    "m1": rng.normal(0.95, 0.5, n) ** 2,
    "m2": rng.normal(1.1, 0.5, n) ** 2,
})

# SPA: does any of m1, m2 beat the benchmark?
spa = losses.select(ps.spa_test("bench", "m1", "m2", n_bootstrap=499, seed=42).alias("spa")).unnest("spa")
print(spa)  # statistic, p_value_consistent, p_value_upper, best_model_idx, p_value_lower
r = spa.row(0, named=True)
assert r["p_value_lower"] <= r["p_value_consistent"] <= r["p_value_upper"]

# MCS with R MCS::MCSprocedure(k = 2) resampling
mcs = losses.select(
    ps.model_confidence_set(
        "bench", "m1", "m2", alpha=0.1, n_bootstrap=499, seed=42,
        bootstrap_method="moving_block", block_length=2,
    ).alias("mcs")
).unnest("mcs")
print(mcs)
# included_models=[0, 1], mcs_p_values=[1.0, 0.593186, 0.07014], elimination_order=[2, 1, 0]
row = mcs.row(0, named=True)
assert row["included_models"] == [i for i, p in enumerate(row["mcs_p_values"]) if p >= 0.1]
# eliminated_models=[2], step_p_values (raw, by step) -> MCS p-values are their running max
assert row["eliminated_models"] == row["elimination_order"][: len(row["eliminated_models"])]
assert row["mcs_p_values"][row["elimination_order"][0]] == row["step_p_values"][0]

# Diebold-Mariano on forecast errors (not losses)
errs = pl.DataFrame({"e1": rng.normal(0, 1.0, n), "e2": rng.normal(0, 1.2, n)})
print(errs.select(ps.diebold_mariano("e1", "e2").alias("dm")).unnest("dm"))  # statistic, p_value
```

---

### Example 14: Kaplan-Meier curve and log-rank test (0.11.0)

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "time":  [6, 6, 6, 7, 10, 13, 16, 22, 23, 1, 1, 2, 2, 3, 4, 4, 5, 5, 8],
    "event": [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    "arm":   ["drug"] * 9 + ["placebo"] * 10,
})

# One survival curve per arm; explode the parallel list fields for one row per time
curves = (
    df.group_by("arm", maintain_order=True)
    .agg(ps.kaplan_meier("time", "event").alias("km"))
    .unnest("km")
    .drop("n")
    .explode(["time", "n_risk", "n_event", "n_censor", "survival",
              "std_err", "ci_lower", "ci_upper", "std_err_log"])
)
print(curves.select("arm", "time", "n_risk", "survival", "ci_lower", "ci_upper"))
drug = curves.filter(pl.col("arm") == "drug")
assert drug["time"].to_list() == [6.0, 7.0, 10.0, 13.0, 16.0, 22.0, 23.0]
assert abs(drug["survival"][0] - 6 / 9) < 1e-12   # 3 events among 9 at risk

# Log-rank test (R survdiff): chi-squared, df, p-value and per-group O / E
lr = df.select(ps.log_rank("time", "event", "arm").alias("lr")).unnest("lr")
assert lr["groups"][0].to_list() == ["drug", "placebo"]
assert lr["df"][0] == 1.0 and lr["p_value"][0] < 0.05
print(lr.explode(["groups", "n", "observed", "expected"]))
```


### Example 15: Evaluating a classifier and a risk model (0.14.0)
```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "model": ["a"] * 8 + ["b"] * 8,
    "y": [0, 0, 1, 1, 0, 1, 1, 0] * 2,
    "p": [0.1, 0.4, 0.35, 0.8, 0.2, 0.9, 0.6, 0.3,
          0.5, 0.5, 0.6, 0.4, 0.3, 0.7, 0.5, 0.6],
})

# Scores per model: AUC (+ exact p-value against random scores), Brier, log-loss
scores = df.group_by("model", maintain_order=True).agg(
    ps.auc("y", "p").alias("auc"),
    ps.brier_score("y", "p").alias("brier"),
    ps.log_loss("y", "p").alias("log_loss"),
).unnest("auc")
print(scores)
assert scores["auc"][0] > scores["auc"][1]

# ROC curve as one row per point
roc = (
    df.filter(pl.col("model") == "a")
    .select(ps.roc_curve("y", "p").alias("roc"))
    .unnest("roc")
    .explode(["thresholds", "fpr", "tpr"])
)
assert roc["fpr"][0] == 0.0 and roc["tpr"][-1] == 1.0

# Thresholded predictions -> metric suite; string labels need pos_label for "binary"
cls = df.with_columns(
    pl.when(pl.col("y") == 1).then(pl.lit("yes")).otherwise(pl.lit("no")).alias("truth"),
    pl.when(pl.col("p") >= 0.5).then(pl.lit("yes")).otherwise(pl.lit("no")).alias("pred"),
)
m = cls.select(
    ps.classification_metrics("truth", "pred", average="binary", pos_label="yes").alias("m")
).unnest("m")
assert 0.0 <= m["f1"][0] <= 1.0
print(cls.select(ps.confusion_matrix("truth", "pred").alias("cm")).unnest("cm"))

# rms::val.prob-style external validation and Harrell's concordance
v = df.filter(pl.col("model") == "a").select(ps.val_prob("y", "p").alias("v")).unnest("v")
c = df.filter(pl.col("model") == "a").select(ps.concordance("y", "p").alias("c")).unnest("c")
assert abs(v["c"][0] - c["c"][0]) < 1e-12        # same ROC area
print(v.select("c", "brier", "intercept", "slope", "eavg"))
```

### Example 16: Monitoring feature drift (0.14.0)
```python
import polars as pl
import polars_statistics as ps

ref = pl.DataFrame({
    "income": [float(30 + (i * 7) % 40) for i in range(200)],
    "segment": ["a", "b", "c", "a"] * 50,
})
cur = pl.DataFrame({
    "income": [float(40 + (i * 7) % 40) for i in range(150)],
    "segment": ["a", "a", "a", "b", "c"] * 30,
})

# One row per feature: evidently's test choice, score, threshold and decision
report = ps.drift_report(ref, cur)
print(report)
assert report["test"].to_list() == ["ks", "chisquare"]
assert report["drifted"].to_list() == [True, True]
d = report.select(ps.dataset_drift("drifted").alias("d")).unnest("d")
assert d["dataset_drift"][0]

# Long form: PSI with credit-scoring quantile bins, per feature, in one group_by
long = pl.concat([
    ref.select(pl.lit("income").alias("feature"), pl.col("income").alias("value"),
               pl.lit(True).alias("is_ref")),
    cur.select(pl.lit("income").alias("feature"), pl.col("income").alias("value"),
               pl.lit(False).alias("is_ref")),
])
psi = long.group_by("feature").agg(
    ps.psi("value", is_reference="is_ref", binning="quantile", n_bins=10).alias("psi")
).unnest("psi")
assert psi["statistic"][0] > 0.25          # large shift

# Category tests on a label column (two null-padded columns)
seg = pl.DataFrame({
    "ref": ref["segment"].head(150),
    "cur": cur["segment"],
})
tests = seg.select(
    ps.jensen_shannon("ref", "cur").alias("js"),
    ps.chisq_drift("ref", "cur").alias("chisq"),
)
assert tests["chisq"].struct.field("p_value")[0] < 0.05
```

### Example 17: Monitoring a classifier without labels (0.14.0)
```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(7)
n = 4000
y = rng.integers(0, 2, n)
score = np.clip(0.3 * y + rng.uniform(0, 0.7, n), 0, 1)
x = np.c_[rng.normal(size=n), rng.normal(size=n)]
x[:, 1] += 0.8 * x[:, 0]                       # correlated features
df = pl.DataFrame({"score": score, "label": y, "x1": x[:, 0], "x2": x[:, 1]})
df = df.with_row_index().with_columns(chunk=pl.col("index") // 500)
ref = df.filter(pl.col("chunk") < 4)
ana = df.filter(pl.col("chunk") >= 4)

# CBPE: fit on the labelled reference, estimate unlabelled chunks
cbpe = ps.CBPE().fit(ref["score"], ref["label"])
band = (
    ref.group_by("chunk").agg(ps.realized_performance("score", "label").alias("r"))
    .unnest("r")
    .select(ps.threshold_band("roc_auc", clamp_lower=0.0, clamp_upper=1.0).alias("b"))
    .unnest("b")
)
est = (
    ana.group_by("chunk", maintain_order=True)
    .agg(ps.cbpe_estimate("score", model=cbpe).alias("e"))
    .unnest("e")
    .with_columns(alert=ps.threshold_alert("roc_auc_value", band["lower"][0], band["upper"][0]))
)
print(est.select("chunk", "roc_auc_value", "roc_auc_sampling_error", "alert"))
assert est["n"].to_list() == [500] * 4

# Reconstruction drift: break the correlation in the last chunk
drift = ps.ReconstructionDrift().fit(ref.select("x1", "x2").to_numpy())
shifted = ana.with_columns(
    x2=pl.when(pl.col("chunk") == 7).then(-pl.col("x2")).otherwise(pl.col("x2"))
)
err = (
    shifted.group_by("chunk", maintain_order=True)
    .agg(ps.reconstruction_error(["x1", "x2"], model=drift).alias("e"))
    .unnest("e")
)
ref_err = (
    ref.group_by("chunk").agg(ps.reconstruction_error(["x1", "x2"], model=drift).alias("e"))
    .unnest("e")
)
b = drift.thresholds(ref_err["value"].to_numpy())
alerts = err.select(ps.threshold_alert("value", b["lower"], b["upper"]))["alert"]
assert alerts.to_list()[-1]

# Persist the reference and reuse it without refitting
state = cbpe.to_dict()
again = ana.select(ps.cbpe_estimate("score", model=state).alias("e")).unnest("e")
assert again["n"][0] == 2000
```

---

## Gotchas / Notes

### ICC requires separate rater columns — not a matrix

The `ps.icc()` expression takes one column per rater as positional arguments, where rows
correspond to subjects. A single column containing a matrix (List or Array dtype) produces
wrong results without raising an error.

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(22)
n = 15
df_raters = pl.DataFrame({
    "rater1": rng.normal(5, 1, n).tolist(),
    "rater2": (rng.normal(5, 1, n) + rng.normal(0, 0.3, n)).tolist(),
    "rater3": (rng.normal(5, 1, n) + rng.normal(0, 0.3, n)).tolist(),
})

# Correct
df_raters.select(ps.icc("rater1", "rater2", "rater3"))

# Wrong (no error, incorrect answer)
# df.select(ps.icc("ratings_matrix_column"))
```

### `kruskal_wallis` and wide-format input

`kruskal_wallis` (like `one_way_anova`) expects one column per group (wide format). It does
not accept a value column plus a group-label column (long format).

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(33)
df_wide = pl.DataFrame({
    "ctrl": rng.normal(0, 1, 25).tolist(),
    "treat_a": rng.normal(0.5, 1, 25).tolist(),
    "treat_b": rng.normal(1.0, 1, 25).tolist(),
})

# Correct: separate columns per group
df_wide.select(ps.kruskal_wallis("ctrl", "treat_a", "treat_b"))

# Wrong: stacked long format inside group_by
# df_long.group_by("group").agg(ps.kruskal_wallis("value"))  # DO NOT DO THIS
```

If `kruskal_wallis` comes back significant, follow with `ps.dunn_test(values, groups)`
(long format — the opposite convention from `kruskal_wallis`'s own wide format) to find
which pairs of groups differ; see the `polars-statistics-anova` skill's post-hoc section.

### `conf_level` and `mu` in Mann-Whitney / Wilcoxon default to `None`

Passing `conf_level=None` (the default) skips computing the Hodges-Lehmann location
estimator and confidence interval, which improves performance for large samples. Pass a
float (e.g., `0.95`) only when you need the CI.

### Rank-biserial sign convention is opposite R's `effectsize::rank_biserial`

`rank_biserial`, `matched_pairs_rank_biserial`, and `rank_biserial_from_u` report `r > 0`
when the *second* sample (`y`) tends to be larger than the first (`x`). R's
`effectsize::rank_biserial` reports the opposite sign for the same comparison. Negate the
estimate when porting an R-authored analysis.

### Expression builders drop non-finite values; PyModel test classes rank them like R

`ps.mann_whitney_u`, `ps.wilcoxon_signed_rank`, `ps.kruskal_wallis`, and the other Group A/B
expression builders silently filter non-finite (`NaN`/`Inf`) rows before computing. The
corresponding PyModel classes (`MannWhitneyU`, `WilcoxonSignedRank`, `KruskalWallis`, ...)
instead rank `+Inf`/`-Inf` as the largest/smallest values (matching R's own `rank()`
behaviour, anofox-statistics 0.4.4) and raise `ValueError` if a `NaN` is present — they do
not silently drop rows. Pick the PyModel class when you need R-matching treatment of
infinite values.

### `bootstrap_ci` supports only `"mean"` / `"median"` / `"std"` — no Python callables

The upstream `anofox_statistics::bootstrap_ci` is generic over a native Rust closure, which
cannot cross the Python FFI boundary (and calling back into Python from a Polars worker
thread risks a GIL-reentrancy deadlock). Only the fixed `{"mean", "median", "std"}`
dispatch is exposed. For any other statistic, resample manually in Python/NumPy.

### One-sided `alternative` gives a one-sided interval on `binom_test` / `prop_test_*` / `fisher_exact*`

Since this plan, passing `alternative="less"` or `alternative="greater"` to `binom_test`,
`prop_test_one`, `prop_test_two`, `fisher_exact`, or `fisher_exact_conditional` returns a
one-sided interval (e.g. `ci_upper = +inf` for `"greater"`), matching R's
`binom.test`/`prop.test`/`fisher.test`. Only `alternative="two-sided"` (the default) gives
a conventional two-sided interval.

### Mann-Whitney / Wilcoxon 0.4.5-0.4.6 retarget — R `wilcox.test` parity, exact gating, `mcnemar_exact`

Since anofox-statistics 0.4.5/0.4.6:
- The `MannWhitneyU` / `WilcoxonSignedRank` PyModel classes' `estimate` and `conf_int` now
  follow R `wilcox.test(conf.int = TRUE)` exactly: a root-finding interval, continuity
  correction applied to the interval (not only the test statistic), one-sided alternatives
  give an interval with an infinite bound, and the signed-rank interval is computed on
  `x - y`.
- `exact=True` is honoured only for `n1 * n2 <= 10,000` (rank-sum) or `<= 300` non-zero
  differences (signed-rank) — larger samples silently fall back to the normal
  approximation (the exact null distribution no longer overflows below these thresholds,
  but is not computed above them).
- `ps.mcnemar_exact` is exact and finite for any `b + c` (previously NaN for large
  discordant-pair counts) — it computes the R `binom.test(b, b+c, 0.5)` p-value via the
  binomial CDF rather than enumerating the binomial PMF.

### Mann-Whitney / Wilcoxon expressions now return the Hodges-Lehmann estimate + CI (0.8.0, UPST-07)

Since this release, `ps.mann_whitney_u` / `ps.wilcoxon_signed_rank` return a 5-field struct —
`{statistic, p_value, estimate, ci_lower, ci_upper}` — on **both** the expression layer and the
`MannWhitneyU` / `WilcoxonSignedRank` PyModel classes. `estimate`/`ci_lower`/`ci_upper` are `NaN`
unless `conf_level` is passed (matching R's `wilcox.test`, which only reports
`estimate`/`conf.int` when `conf.int = TRUE`); both layers are validated against R
`wilcox.test(conf.int = TRUE)` on the same 126-case reference fixture, including infinite
one-sided bounds. The PyModel classes additionally expose `null_value` (the hypothesized
location shift under H0, i.e. `mu`). No layer is limited to `{statistic, p_value}` anymore.

### SPA: `p_value_consistent` / `p_value_upper` were swapped before 0.10.0 (changed in 0.10.0)

In releases before 0.10.0, `ps.spa_test` and `ps.mspe_adjusted` returned the two p-values in
each other's fields. They are now correct: `p_value_lower <= p_value_consistent <=
p_value_upper` (Hansen's SPA_l, SPA_c, SPA_u). `statistic` is now Hansen's (2005) studentized
statistic, about `sqrt(n)` smaller than before. Re-check any thresholds or stored results
that used `statistic`, `p_value_consistent` or `p_value_upper` from an older release.

### MCS follows Hansen-Lunde-Nason / R `MCS::MCSprocedure` (changed in 0.10.0)

`ps.model_confidence_set` now shares one set of bootstrap indices across all elimination
steps, reports MCS p-values as running maxima, and drops the `(c + 1) / (B + 1)` correction.
The result no longer depends on hash-map order. `mcs_p_value` and `included_models` can
therefore differ from earlier releases for the same data and seed. To match R exactly, use
`bootstrap_method="moving_block"` with `block_length=k` (R's `k`).

### `TTestInd` / `TTestPaired` one-sided `conf_int` has an infinite bound (changed in 0.10.0)

For `alternative="less"` / `"greater"`, the PyModel `conf_int` is now the one-sided
interval, as R `t.test`: `(-inf, upper)` for `"less"`, `(lower, inf)` for `"greater"`.
Earlier releases returned the two-sided interval. `ps.ttest_1samp` behaves the same way.

```python
import numpy as np
from polars_statistics import TTestInd

rng = np.random.default_rng(42)
m = TTestInd(alternative="greater").fit(rng.normal(0.5, 1, 30), rng.normal(0, 1, 30))
lower, upper = m.conf_int
assert np.isinf(upper)
```

### `semi_partial_cor` with several covariates residualizes jointly (changed in 0.10.0)

With two or more covariates, `ps.semi_partial_cor` now residualizes `y` on all covariates
together, as R `ppcor::spcor.test`. Earlier releases used one covariate at a time, so
multi-covariate estimates change. Single-covariate results are unchanged.

### Exact one-sided Wilcoxon / Mann-Whitney no longer round small tails to 0 (changed in 0.10.0)

`ps.wilcoxon_signed_rank` / `ps.mann_whitney_u` (and the PyModel classes) with `exact=True`
and `alternative="greater"` returned exactly `0` for small upper tails from about `n = 60`.
They now return the tiny but non-zero p-value of R `wilcox.test(exact = TRUE)`.

### Distribution tests: pick by data type and sample count

`ks_test_2sample` is designed for continuous data (with ties, the exact p-value is the exact
conditional one, as R >= 4.2); `epps_singleton_test` also works for discrete data but needs at
least 5 observations per sample; `ad_test_ksamp` is the only one for three or more samples
and, like `kruskal_wallis`, wants one column per sample (wide format).

### Time-series diagnostics read rows in order

`acf`, `pacf`, `ljung_box`, `box_pierce` and `durbin_watson_test` treat the rows as the time
order. Sort by time before calling (`df.sort("date")`); inside `group_by(...).agg(...)` each
group's rows keep their frame order. Non-finite values are dropped, which closes gaps rather
than leaving them.

### Association measures: `statistic` is now z, the SE is in `se` (changed in 0.11.0)

In `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef` the `statistic`
field held the standard error before 0.11.0. It now holds the z statistic (`kappa / se`
for `cohen_kappa`; NaN for the other three, which have no upstream test) and the SE moved
to the new `se` field, followed by `ci_lower` / `ci_upper`. Code that read the SE from
`statistic` must read `se`. For V, phi and C the value was always NaN, so only its
meaning changed.

Known discrepancy: the kappa SE is upstream's approximation, not the Fleiss-Cohen-Everitt
SE of R `psych::cohen.kappa`, so kappa's `statistic`, `p_value` and 95% interval are
approximate. Compare the kappa `estimate` with R, not its SE.

### Scalar-argument categorical functions (`binom_test`, `fisher_exact`, etc.)

These functions take scalar integers directly, not Polars column references. Use them in
`pl.select(ps.binom_test(7, 10))` or as standalone expressions without a row iterator.
Passing column names will raise a type error.

### TOST `bounds_type="cohen_d"` only for t-test variants

The Cohen's d bounds type is supported only for `tost_t_test_one_sample`,
`tost_t_test_two_sample`, and `tost_t_test_paired`. Using it with other TOST functions
(Wilcoxon, bootstrap, Yuen) will raise an error.

### `chisq_goodness_of_fit` with default expected

When `expected=None`, the test assumes all categories are equally likely. Provide an
explicit `expected` column when the theoretical distribution is non-uniform.

### Struct column naming after group_by

After `df.group_by(...).agg(ps.ttest_ind("a","b").alias("t"))`, pass the column name
explicitly to `ps.unnest()`:

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(44)
df_ab = pl.DataFrame({
    "a": rng.normal(0.0, 1.0, 30).tolist(),
    "b": rng.normal(0.5, 1.0, 30).tolist(),
    "cohort": ["X"] * 15 + ["Y"] * 15,
})
result = df_ab.group_by("cohort").agg(ps.ttest_ind("a", "b").alias("t"))

ps.unnest(result, "t")   # correct
# ps.unnest(result)      # raises ValueError when multiple Struct columns are present
```

### Accessing PyModel properties before fitting

All PyModel test classes raise `PyRuntimeError("Model not fitted")` when accessing fitted
properties on an unfitted instance. Use `model.is_fitted()` before accessing results in
conditional contexts.

---

## See also

- polars-statistics-anova
- polars-statistics-regression
- polars-statistics-results
- polars-statistics-getting-started
