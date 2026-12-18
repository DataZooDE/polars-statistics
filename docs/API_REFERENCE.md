# polars-statistics API Reference

> **Note:** This documentation has been reorganized into modular files for easier navigation.
> See the **[new modular API documentation](api/README.md)** for a better experience.

> **Version:** 0.4.0
> **Last Updated:** 2026-01-17

Complete API reference for polars-statistics. For quick start examples, see the [README](https://github.com/DataZooDE/polars-statistics#readme).

## New in 0.15.0 (unreleased)

The rms toolkit, phase 2. See [Term Tests: Wald ANOVA & fastbw](api/regression/rms-anova.md).

- **Term tests** — `wald_anova` (`rms::anova` Wald chunk tests per term, with nonlinear,
  interaction and total rows) and `fastbw` (`rms::fastbw` backward step-down), as
  expressions that fit OLS or logistic models per group, and as `wald_anova_from_fit` /
  `fastbw_from_fit` on any fit's coefficients and covariance.
- **Effects** — `rms_summary` (`summary.rms` inter-quartile effects and odds ratios),
  `rms_contrast` (`contrast.rms`, single and double contrasts) and `rms_predict`
  (`Predict` curves, pointwise or simultaneous bands) and `rms_nomogram` (`nomogram`, with a
  probability axis), fitting OLS or logistic models per group; `rms_nomogram_from_fit`
  takes any fit's coefficients; `Terms.with_knots(df)` freezes spline knots. See
  [Effects, Contrasts, Predict & Nomogram](api/regression/rms-effects.md).
- **Penalized models** — `rms_penalized` (`ols` / `lrm` with rms's term-aware penalty:
  simple, nonlinear, interaction and nonlinear-interaction strengths; sandwich SEs and
  effective d.f. per term) and `pentrace` (grid of penalties by corrected AIC, AIC or BIC).
  See [Penalized Models & pentrace](api/regression/rms-penalty.md).
- **Validation** — `rms_validate` (`validate`: optimism-corrected Dxy, R², slope, ... by
  bootstrap, cross-validation or .632), `rms_calibrate` (`calibrate`), `rms_calibrate_cph`
  (`calibrate.cph`, KM method) and `rms_bootcov` (`bootcov`, ordinary or cluster). See
  [Validation, Calibration & bootcov](api/regression/rms-validation.md).
- **Formula terms** — spline interactions `rcs(x, 4) * z`, `rcs(x, 4):rcs(z, 3)`, rms's
  restricted `rcs(x, 4) %ia% rcs(z, 3)`, and categorical terms `cat(g, c(...))`; a repeated
  term is kept once. `Terms.rms_kwargs()` and the `TermInfo` fields `interaction_of` and
  `restricted`. See [Regression Splines & Terms](api/regression/splines.md).

## New in 0.14.0

0.12.0 and 0.13.0 were not published; their additions ship in 0.14.0. Model evaluation,
four model families, data drift, model monitoring, and regression splines and
transformations, all from `anofox-statistics` 0.10.1 /
`anofox-regression` 0.12.2 (the engines are unchanged since 0.10.0). The modular pages
hold the full signatures and output structs; this list is only an index.

- **Model evaluation** — binary scores `auc`, `brier_score`, `log_loss`; curves
  `roc_curve`, `pr_curve`, `calibration_curve`; the AUC null distribution
  `auc_null_quantile` / `auc_null_p_value`; metric suites `confusion_matrix`,
  `classification_metrics`, `regression_metrics`, `ndcg_at_k`, `ranking_metrics`;
  Harrell's accuracy indexes `concordance`, `rcorr_cens`, `lrm_stats`, `val_prob`,
  `gini_md`, `effective_sample_size`, `r2_measures`, `nagelkerke_r2`. See
  [Model Evaluation](api/tests/evaluation.md).
- **Ordinal regression** — the `Ordinal` class (`rms::orm` / `lrm` / `MASS::polr`: five
  links, continuous outcomes, weights, offsets, ridge penalty, `rms::robcov` cluster SEs)
  and the `ordinal`, `ordinal_summary`, `ordinal_predict`, `ordinal_predict_proba` and
  `ordinal_po_test` expressions; the `ContinuationRatio` class and the
  `continuation_ratio`, `continuation_ratio_summary` and `continuation_ratio_predict`
  expressions. See [Ordinal & Multi-class](api/regression/ordinal.md) and
  [Ordinal & Multi-class Classes](api/classes/ordinal.md).
- **Multinomial logistic regression** — the `MultinomialLogistic` class and the
  `multinomial_logistic` / `multinomial_logistic_predict` expressions. See
  [Ordinal & Multi-class](api/regression/ordinal.md#multinomial-logistic-regression).
- **Generalized least squares** — the `GLS` class (`nlme::gls`: AR(1), CAR(1), compound
  symmetry, spatial and unstructured correlation; varIdent / varPower / varExp; REML or
  ML) and the `gls`, `gls_summary` and `gls_predict` expressions. See
  [GLS](api/regression/gls.md) and [GLS & Mediation Classes](api/classes/gls.md).
- **Causal mediation** — the `Mediation` class (`mediation::mediate` for linear models)
  and the `mediate` / `mediate_summary` expressions. See
  [Causal Mediation](api/regression/mediation.md).
- **Data drift** — binned divergences `psi`, `kl_divergence`, `jensen_shannon`,
  `hellinger` and `binned_proportions`; category drift tests `tvd_test`, `drift_z_test`,
  `chisq_drift`, `g_drift`; evidently's `column_drift` (18 tests) and `dataset_drift`;
  `energy_distance_1d`, `empirical_mmd_bandwidth`; and the Python helper `drift_report`.
  See [Data Drift](api/tests/drift.md).
- **Model monitoring** — the fitted-reference classes `IsotonicCalibrator`,
  `PlattCalibrator`, `PCA`, `ReconstructionDrift` and `CBPE`; the expressions `calibrate`,
  `pca_transform`, `pca_reconstruct`, `pca_reconstruction_error`, `reconstruction_error`,
  `reconstruction_row_errors`, `cbpe_estimate`, `threshold_band`, `threshold_alert`,
  `realized_performance`; embedding drift `embedding_distance_drift`,
  `embedding_ratio_drift`, `embedding_mmd_drift`, `embedding_mmd_bandwidth`. See
  [Model Monitoring](api/tests/monitoring.md) and
  [Monitoring Classes](api/classes/monitoring.md).
- **Regression splines and terms** — `rcs`, `rcs_knots`, `rcs_restate`, `lsp`, `bspline`,
  `bspline_knots`; the formula terms `rcs()`, `lsp()` and `bs()`; and `Terms` /
  `terms()`, which maps each term to its design columns. See
  [Regression Splines & Terms](api/regression/splines.md).
- **Response transformations** — `box_cox`, `box_cox_transform`, `box_cox_inverse`,
  `smearing_estimate`, and `Hmisc::areg` as the `areg` expression and the `Areg` class.
  See [Response Transformations](api/regression/transform.md).

No behaviour changes: every existing function, class, default and output field is
unchanged (see the [Migration Guide](migration.md#upgrading-from-011-to-014)).

## New in 0.11.0

Survival analysis, new distribution distances and the remaining regression options of
`anofox-statistics` 0.10.1 / `anofox-regression` 0.12.2 (the engines are unchanged since
0.10.0). The modular pages hold the full signatures and output structs; this list is only
an index.

- **Survival analysis** — `kaplan_meier` and `log_rank`
  ([Survival Tests](api/tests/survival.md)); Cox proportional hazards: the `CoxPH` class
  and the `coxph`, `coxph_summary`, `coxph_predict` and `cox_zph` expressions (strata,
  `(entry, time]` data, weights, offsets, clusters); AFT survival curves and quantiles
  (`AFT.survival_curve` / `quantiles`, `aft_predict_survival_curve`,
  `aft_predict_quantiles`), AFT residuals, `cluster_vcov` and `aft_summary(cluster=)`. See
  [Survival Regression](api/regression/survival.md) and
  [Survival Classes](api/classes/survival.md).
- **Distribution distances** — `wasserstein_distance`, `wasserstein_test`, `mmd_test_nd`
  and `mmd_test(kernel=)` (gaussian, laplacian, linear, polynomial). See
  [Modern Distribution Tests](api/tests/forecast.md#modern-distribution-tests).
- **New fields on existing tests** — t-test / Yuen / Brunner–Munzel `df`, means and CIs;
  `brown_forsythe` `df1` / `df2`; `kruskal_wallis` `df`; ANOVA group, cell and marginal
  means, total and subjects rows, Mauchly chi-square and corrected d.f.; `dagostino`
  z-scores; `distance_cor` `dcov` / `dvar_x` / `dvar_y`; the two one-sided tests on every
  `tost_*`; `clark_west` `p_value_two_sided`; `model_confidence_set` `eliminated_models` /
  `step_p_values`; `chisq_test` / `g_test` / `chisq_goodness_of_fit` `expected` and
  `residuals`; `se` / `ci_lower` / `ci_upper` on the association measures. Block
  bootstraps gain `sample_indices`. See [Parametric Tests](api/tests/parametric.md),
  [Categorical Tests](api/tests/categorical.md), [TOST](api/tests/tost.md) and
  [Output Structures](api/outputs.md).
- **GLM inference** — `vcov`, `cluster_vcov`, `lr_test`, `model_lr_test`,
  `profile_confint`, `score_test` and `wald_test` on the GLM classes; the `lr_test`,
  `glm_score_test` and `profile_confint` expressions and the `wald_test` function;
  `offset=`, binomial `weights=`, `Poisson(link=)`, `Gamma(link_power=)`; the `gamma`,
  `gamma_summary` and `gamma_predict` expressions; GLMM `n_agq=` and fit statistics. See
  [GLM Model Classes](api/classes/glm.md),
  [Model Comparison](api/regression/inference.md) and [GLM Models](api/regression/glm.md).
- **Quantile regression inference** — `Quantile.inference` / `predict_interval` /
  `process`, `quantile_summary(se=)`, `quantile_predict(interval="confidence")` and the
  `quantile_process` expression. See [Summary & Predict](api/regression/summary-predict.md).
- **Missing values and model options** — `na_action=` (`"omit"`, `"exclude"`, `"fail"`,
  `"pass"`) on `OLS`, `WLS`, `Ridge`, `ElasticNet` and the GLM classes; `WLS` fit
  statistics; `lambda_scaling="glmnet"`, `max_iter` / `tol` on the ridge / elastic-net /
  lasso expressions; `Ridge.vcov` / `select_lambda`; `LmDynamic(auto_span=True)`;
  `RLS.update`; `ALM.vcov`; `PSpline.predict_interval` / `from_parts`; new getters on
  `LARS`, `BayesianRidge`, `ARD`, `BLS`, `Huber`, `PLS` and `Isotonic`. See
  [Linear Model Classes](api/classes/linear.md).
- **Diagnostics** — `variance_decomposition`, `generalized_vif` `df` / `adjusted_gvif`,
  `nested_f_test` with column positions, `anova_table(rank_tolerance=)`,
  `breusch_pagan(z=)`, `PenalizedGLM.augment` / `predict_se` / `partial_residuals`. See
  [Diagnostics](api/regression/diagnostics.md).

**Behaviour change** (details in the
[changelog](https://github.com/DataZooDE/polars-statistics/blob/main/CHANGELOG.md) and
the [Migration Guide](migration.md#upgrading-from-010-to-011)): in `cohen_kappa`,
`cramers_v`, `phi_coefficient` and `contingency_coef` the `statistic` field is now the z
statistic (NaN for the last three) and the standard error moved to the new `se` field.
All other changes only append fields.

## New in 0.10.0

Upstream crate refresh (`anofox-statistics` 0.10.1, `anofox-regression` 0.12.2).
The modular pages below hold the full signatures and output structs; this list is
only an index.

- **New tests** — `ttest_1samp` ([Parametric Tests](api/tests/parametric.md));
  `ks_test_2sample`, `ad_test_ksamp`, `cvm_test_2sample`, `epps_singleton_test`
  ([Non-Parametric Tests](api/tests/nonparametric.md#two-sample-and-k-sample-distribution-tests)).
- **Time-series diagnostics** — `acf`, `pacf`, `ljung_box`, `box_pierce`,
  `durbin_watson_test`. See [Time-Series Diagnostics](api/tests/timeseries.md).
- **New options and fields on existing tests** — `p_adjust(n=)`,
  `pairwise_t_test(conf_level=)` with real `ci_lower`/`ci_upper`;
  `spa_test`/`mspe_adjusted` gain `p_value_lower`; `model_confidence_set` gains
  `bootstrap_method` and the fields `mcs_p_values`, `elimination_order`;
  `mmd_test(bandwidth=)` with a trailing `bandwidth` field;
  `bootstrap_mean_ci(method=)` / `bootstrap_ci(method=, block_length=)`; new
  `MovingBlockBootstrap` class. See [Forecast Tests](api/tests/forecast.md),
  [Post-hoc Tests](api/tests/posthoc.md),
  [Effect Sizes & Bootstrap CIs](api/tests/effect-sizes.md) and
  [Bootstrap Classes](api/classes/bootstrap.md).
- **Regression inference** — `predict_se()` on `OLS`, `WLS`, `Ridge`, `Logistic`, `Probit`,
  `Cloglog`, `Poisson`, `NegativeBinomial`, `Tweedie` and `Gamma`,
  `se=True` on the `*_predict` expressions, `OLS`/`WLS` `vcov()` / `hc_vcov()` /
  `cluster_vcov()`. See [Summary & Predict](api/regression/summary-predict.md) and
  [Linear Model Classes](api/classes/linear.md).
- **Model comparison and heteroskedasticity** — `nested_f_test`, `anova_table`,
  `breusch_pagan`, `white_test`. See
  [Model Comparison & Heteroskedasticity](api/regression/inference.md).
- **Diagnostics** — `partial_residuals`, `added_variable`, `press` on `OLS`/`WLS`,
  `Ridge.loo`, `detect_separation`, and leave-one-out fields in `augment`. See
  [Diagnostics](api/regression/diagnostics.md) and [Linear Model Classes](api/classes/linear.md).
- **Model options** — `weights=` for `Poisson`/`Gamma`/`Tweedie`/`Quantile` `fit`,
  `Poisson(estimate_dispersion=True)` + `dispersion`, `Quantile(alpha=)` /
  `quantile(alpha=)`, `Huber(scale="joint")` / `huber(scale="joint")`,
  `Ridge(conditioning_aware=...)` + `effective_lambda`,
  `TheilSen(compute_inference=True, ci_method=...)`, GLMM Satterthwaite inference
  (`satterthwaite`, `satterthwaite_df`, `vcov`, `inference`, `random_effects_se`,
  `random_effects_se_matrix`), `BayesianRidge`/`ARD` `credible_intervals` and
  `predict_std`, `PSpline.lambda_`. See [Linear Model Classes](api/classes/linear.md)
  and [GLM Model Classes](api/classes/glm.md).

**Behaviour changes** (details in the
[changelog](https://github.com/DataZooDE/polars-statistics/blob/main/CHANGELOG.md) and
the [Migration Guide](migration.md#upgrading-from-09-to-010)):
`spa_test` `p_value_consistent` and `p_value_upper` were swapped before 0.10 and the
statistic is now studentized; `model_confidence_set` follows `MCS::MCSprocedure`;
`elastic_net` / `ElasticNet` now return the true elastic-net solution;
`PenalizedGLM.model_info["model_type"]` is `"glm"`; condition-number severity labels
use the scale-free Belsley–Kuh–Welsch index; PyModels drop rows with NaN in `fit`;
`NegativeBinomial`/`Probit`/`Cloglog`/`Tweedie` default to `tol=1e-8`;
`LmDynamic` defaults to `max_models=4096`; supported Python polars is `>=1.10,<3`.

## New in 0.8.0

Upstream crate refresh (`anofox-statistics` 0.4.6, `anofox-regression` 0.5.16) —
new builders and PyModel options:

- **Effect sizes & bootstrap CIs** — `cohens_d`, `cohens_d_one_sample`,
  `rank_biserial`, `matched_pairs_rank_biserial`, `rank_biserial_from_u`,
  `bootstrap_mean_ci`, `bootstrap_ci`. See
  [Effect Sizes & Bootstrap CIs](api/tests/effect-sizes.md).
- **Normality** — `jarque_bera`. See
  [Distributional Tests](api/tests/distributional.md).
- **Categorical** — `conf_level` on `binom_test` / `prop_test_one` /
  `prop_test_two` / `fisher_exact`; `fisher_exact`'s struct gains
  `ci_lower`/`ci_upper`; new `fisher_exact_conditional`. See
  [Categorical Tests](api/tests/categorical.md).
- **Robust regression inference** — `Huber(compute_inference=True)`,
  `RANSAC(compute_inference=True)` + `RANSAC.inlier_fit()`,
  `TheilSen(univariate_pairwise=True)`,
  `OLS`/`WLS`/`Ridge.variance_factor()`/`.leverage_new()`, Ridge sandwich
  inference. See [Linear Models](api/classes/linear.md).
- **GLM-family options** — `NegativeBinomial(estimate_dispersion=True)`,
  `RLS(initial_p_diagonal=...)`, `GLMM.z_values`/`p_values`/`conf_int(level)`.
  See [GLM Models](api/classes/glm.md).
- **Penalized GLM and survival regression** (`anofox-regression` 0.5.16,
  bumped to 0.5.22) — `PenalizedGLM`/`ps.penalized_glm*` (priors, ridge,
  offsets, 6 families) and `AFT`/`ps.aft*` (Weibull/exponential/log-normal/
  log-logistic, right censoring). See
  [Penalized GLM](api/regression/penalized-glm.md),
  [Survival Regression (AFT)](api/regression/survival.md),
  [GLM Model Classes](api/classes/glm.md), and
  [Survival Model Classes](api/classes/survival.md).

### New in 0.8.0 (Upstream API Wave 2, Phase 16.3)

Full exposure of `anofox-statistics` 0.4.7 and `anofox-regression`
0.5.17–0.5.22's remaining additions:

- **Post-hoc tests & multiple comparisons** — `tukey_hsd`, `pairwise_t_test`,
  `dunn_test`, `p_adjust`, `ptukey`, `qtukey`. See
  [Post-hoc Tests & Multiple Comparisons](api/tests/posthoc.md).
- **Empirical-Bayes shrinkage** — `ps.eb_shrink`. See
  [Empirical-Bayes Shrinkage](api/regression/shrinkage.md).
- **Per-observation diagnostics** — `ps.augment` expression and `.augment()`
  on `OLS`, `WLS`, and all eight GLM PyModel classes. See the
  [Augment section of Diagnostics](api/regression/diagnostics.md#augment-per-observation-diagnostics).
- **GLM/OLS/WLS inference getters** — `intercept_std_error`/
  `intercept_t_statistic`/`intercept_p_value`/`intercept_conf_interval`,
  `t_statistics`/`conf_interval_lower`/`upper`, and `compute_inference`/
  `confidence_level` kwargs. See [GLM Model Classes](api/classes/glm.md) and
  [Linear Model Classes](api/classes/linear.md).
- **GLMM** — `negative_binomial`/`gamma`/`tweedie` families, `offset`,
  `random_slopes_per_factor`, and the per-factor covariance/SD/BLUP
  accessors. See the GLMM section of [GLM Model Classes](api/classes/glm.md).
- **`model_info`** on every fitted PyModel class. See
  [Linear Model Classes](api/classes/linear.md) and
  [GLM Model Classes](api/classes/glm.md).
- **`alias_tolerance`** on `OLS`/`WLS` and the `ols`/`wls` expression family.
  See [Linear Model Classes](api/classes/linear.md).
- **LARS** `adj_r_squared`/`mse`/`rmse` getters. See
  [Linear Model Classes](api/classes/linear.md).

---

## Table of Contents

- [Conventions](#conventions)
- [Statistical Tests](#statistical-tests)
  - [Parametric Tests](#parametric-tests)
  - [Non-Parametric Tests](#non-parametric-tests)
  - [Distributional Tests](#distributional-tests)
  - [Forecast Comparison Tests](#forecast-comparison-tests)
  - [Modern Distribution Tests](#modern-distribution-tests)
  - [Correlation Tests](#correlation-tests)
  - [Categorical Tests](#categorical-tests)
  - [TOST Equivalence Tests](#tost-equivalence-tests)
  - [Survival Analysis](#survival-analysis)
- [Regression Models](#regression-models)
  - [Linear Models](#linear-models)
  - [Diagnostics](#diagnostics)
  - [GLM Models](#glm-models)
  - [Augmented Linear Model (ALM)](#augmented-linear-model-alm)
  - [Dynamic Linear Model (LmDynamic)](#dynamic-linear-model-lmdynamic)
  - [Demand Classification (AID)](#demand-classification-aid)
  - [Formula Syntax](#formula-syntax)
  - [Summary Functions](#summary-functions)
  - [Prediction Functions](#prediction-functions)
- [Model Classes](#model-classes)
  - [Linear Model Classes](#linear-model-classes)
  - [GLM Model Classes](#glm-model-classes)
  - [ALM Class](#alm-class)
  - [LmDynamic Class](#lmdynamic-class)
  - [Aid Class](#aid-class)
  - [Test Model Classes](#test-model-classes)
- [Bootstrap Methods](#bootstrap-methods)
- [Output Structures](#output-structures)

---

## Conventions

### Expression API

All functions work as Polars expressions and integrate with `group_by`, `over`, and lazy evaluation:

```python
import polars as pl
import polars_statistics as ps

# With group_by (aggregation)
df.group_by("group").agg(ps.ols("y", "x1", "x2").alias("model"))

# With over (window function)
df.with_columns(ps.ols("y", "x1", "x2").over("group").alias("model"))

# Lazy evaluation
df.lazy().group_by("group").agg(ps.ttest_ind("x", "y")).collect()
```

### Column References

All functions accept column names as strings or `pl.Expr`:

```python
ps.ols("y", "x1", "x2")              # String column names
ps.ols(pl.col("y"), pl.col("x1"))   # Polars expressions
ps.ols("y", pl.col("x1") * 2)       # Mixed / transformed
```

### Return Types

- **Statistical tests** return a struct with `statistic` and `p_value` fields
- **Regression models** return a struct with model-specific fields (see [Output Structures](#output-structures))
- **Summary functions** return `List[Struct]` with coefficient statistics
- **Prediction functions** return `Struct{prediction, lower, upper}` per row

[↑ Back to top](#table-of-contents)

---

## Statistical Tests

### Parametric Tests

#### `ttest_ind`

Independent samples t-test (Welch's t-test by default).

```python
ps.ttest_ind(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
    equal_var: bool = False,         # False = Welch's, True = Student's
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, mean_x: Float64, mean_y: Float64, ci_lower: Float64, ci_upper: Float64}` (`df` onwards since 0.11.0)

---

#### `ttest_paired`

Paired samples t-test.

```python
ps.ttest_paired(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, mean_x: Float64, mean_y: Float64, ci_lower: Float64, ci_upper: Float64}` (`df` onwards since 0.11.0; `mean_x` is the mean difference, `mean_y` is NaN)

---

#### `brown_forsythe`

Brown-Forsythe test for equality of variances.

```python
ps.brown_forsythe(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df1: Float64, df2: Float64}` (`df1` / `df2` since 0.11.0)

---

#### New in 0.6.0: `one_way_anova`, `two_way_anova`, `repeated_measures_anova`, `energy_distance_nd`

See [Parametric Tests](api/tests/parametric.md) and [Forecast/Distribution Tests](api/tests/forecast.md).

---

#### `yuen_test`

Yuen's test for trimmed means (robust to outliers).

```python
ps.yuen_test(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    trim: float = 0.2,  # Proportion to trim from each tail
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, diff: Float64, trimmed_mean_x: Float64, trimmed_mean_y: Float64, ci_lower: Float64, ci_upper: Float64}` (`df` onwards since 0.11.0)

---

### Non-Parametric Tests

#### `mann_whitney_u`

Mann-Whitney U test (Wilcoxon rank-sum test).

```python
ps.mann_whitney_u(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    conf_level: Optional[float] = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, estimate: Float64,
ci_lower: Float64, ci_upper: Float64}` — *New in 0.8.0:* the trailing
Hodges-Lehmann `estimate`/`ci_lower`/`ci_upper` fields are `NaN` unless
`conf_level` is given, matching R `wilcox.test(conf.int = TRUE)`.

---

#### `wilcoxon_signed_rank`

Wilcoxon signed-rank test for paired samples.

```python
ps.wilcoxon_signed_rank(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    conf_level: Optional[float] = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, estimate: Float64,
ci_lower: Float64, ci_upper: Float64}` — *New in 0.8.0:* the trailing
Hodges-Lehmann `estimate`/`ci_lower`/`ci_upper` fields are `NaN` unless
`conf_level` is given, matching R `wilcox.test(conf.int = TRUE)`.

---

#### `kruskal_wallis`

Kruskal-Wallis H test for comparing 3+ independent groups.

```python
ps.kruskal_wallis(
    *groups: Union[pl.Expr, str],  # 3 or more groups
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64}` (`df` since 0.11.0)

---

#### `brunner_munzel`

Brunner-Munzel test for stochastic equality.

```python
ps.brunner_munzel(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, estimate: Float64, ci_lower: Float64, ci_upper: Float64}` (`df` onwards since 0.11.0; the CI is NaN unless `alpha` is given)

---

### Distributional Tests

#### `shapiro_wilk`

Shapiro-Wilk test for normality.

```python
ps.shapiro_wilk(
    x: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

#### `dagostino`

D'Agostino-Pearson test for normality.

```python
ps.dagostino(
    x: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, z_skewness: Float64, z_kurtosis: Float64}` (z-scores since 0.11.0)

---

### Forecast Comparison Tests

#### `diebold_mariano`

Diebold-Mariano test for equal predictive accuracy.

```python
ps.diebold_mariano(
    errors1: Union[pl.Expr, str],
    errors2: Union[pl.Expr, str],
    loss: str = "squared",  # "squared", "absolute"
    horizon: int = 1,       # Forecast horizon
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

#### `permutation_t_test`

Permutation-based t-test (non-parametric).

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

---

#### `clark_west`

Clark-West test for nested model comparison.

```python
ps.clark_west(
    restricted_errors: Union[pl.Expr, str],
    unrestricted_errors: Union[pl.Expr, str],
    horizon: int = 1,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, p_value_two_sided: Float64}` (`p_value` is one-sided; `p_value_two_sided` since 0.11.0)

---

#### `spa_test`

Superior Predictive Ability (SPA) test.

```python
ps.spa_test(
    benchmark: Union[pl.Expr, str],     # benchmark losses
    *models: Union[pl.Expr, str],       # one loss column per model
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

#### `model_confidence_set`

Model Confidence Set (MCS) for model selection.

```python
ps.model_confidence_set(
    *models: Union[pl.Expr, str],       # one loss column per model
    alpha: float = 0.1,
    statistic: str = "range",  # "range" (T_R) or "max" (T_max)
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
    bootstrap_method: str = "stationary",  # "moving_block", "circular", "iid"
) -> pl.Expr
```

**Returns:** `Struct{included_models: List[UInt32], mcs_p_value: Float64, mcs_p_values: List[Float64], elimination_order: List[UInt32], eliminated_models: List[UInt32], step_p_values: List[Float64]}` (see [Forecast Tests](api/tests/forecast.md#model_confidence_set))

---

#### `mspe_adjusted`

MSPE-Adjusted SPA test for nested models.

```python
ps.mspe_adjusted(
    benchmark: Union[pl.Expr, str],     # benchmark forecast errors
    *models: Union[pl.Expr, str],       # errors of the competing models
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

### Modern Distribution Tests

#### `energy_distance`

Energy Distance test for comparing distributions.

```python
ps.energy_distance(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

#### `mmd_test`

Maximum Mean Discrepancy (MMD) test with a Gaussian (default), Laplacian, linear or
polynomial kernel (`kernel=` and its options are new in 0.11.0).

```python
ps.mmd_test(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    n_permutations: int = 999,
    seed: int | None = None,
    bandwidth: float | str = "median",
    kernel: str = "gaussian",  # "gaussian", "laplacian", "linear", "polynomial"
    degree: int = 2,
    scale: float = 1.0,
    offset: float = 1.0,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, bandwidth: Float64}`

---

#### `mmd_test_nd`

Multivariate MMD test (new in 0.11.0): `mmd_test` on rows of `x_cols` / `y_cols`.

```python
ps.mmd_test_nd(
    x_cols: list, y_cols: list,
    n_permutations: int = 999, seed: int | None = None,
    bandwidth: float | str = "median", kernel: str = "gaussian",
    degree: int = 2, scale: float = 1.0, offset: float = 1.0,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, bandwidth: Float64}`

---

#### `wasserstein_distance` / `wasserstein_test`

p-Wasserstein distance and its permutation test (new in 0.11.0).

```python
ps.wasserstein_distance(x, y, p: float = 1.0) -> pl.Expr
ps.wasserstein_test(x, y, p: float = 1.0, n_permutations: int = 999, seed: int | None = None)
```

**Returns:** `Struct{distance: Float64}` /
`Struct{distance: Float64, distance_normed: Float64, p_value: Float64}`

---

### Correlation Tests

#### `pearson`

Pearson correlation coefficient with hypothesis test.

```python
ps.pearson(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `spearman`

Spearman rank correlation coefficient with hypothesis test.

```python
ps.spearman(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `kendall`

Kendall's tau correlation coefficient with hypothesis test.

```python
ps.kendall(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    variant: str = "b",  # "a", "b", or "c"
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `distance_cor`

Distance correlation with permutation test. Detects both linear and nonlinear associations.

```python
ps.distance_cor(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    n_permutations: int = 999,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32, dcov: Float64, dvar_x: Float64, dvar_y: Float64}` (`dcov` / `dvar_x` / `dvar_y` V-statistics since 0.11.0; `ci_lower` / `ci_upper` are always NaN)

---

#### `partial_cor`

Partial correlation controlling for covariates.

```python
ps.partial_cor(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    covariates: list[Union[pl.Expr, str]],
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `semi_partial_cor`

Semi-partial (part) correlation. Controls for covariates in y only.

```python
ps.semi_partial_cor(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    covariates: list[Union[pl.Expr, str]],
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `icc`

Intraclass Correlation Coefficient (ICC). Note: Placeholder implementation.

```python
ps.icc(
    values: Union[pl.Expr, str],
    icc_type: str = "icc1",  # "icc1", "icc2", "icc3", "icc2k", "icc3k"
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

### Categorical Tests

#### `binom_test`

Exact binomial test.

```python
ps.binom_test(
    successes: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `prop_test_one`

One-sample proportion test (normal approximation).

```python
ps.prop_test_one(
    successes: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `prop_test_two`

Two-sample proportion test.

```python
ps.prop_test_two(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
    alternative: str = "two-sided",
    correction: bool = False,  # Yates' continuity correction
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, ci_lower: Float64, ci_upper: Float64, n: UInt32}`

---

#### `chisq_test`

Chi-square test for independence in contingency table.

```python
ps.chisq_test(
    data: Union[pl.Expr, str],  # Flattened contingency table (row-major)
    n_rows: int = 2,
    n_cols: int = 2,
    correction: bool = False,  # Yates' continuity correction
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, n: UInt32, expected: List(List(Float64)), residuals: List(List(Float64))}` (`expected` / `residuals` since 0.11.0)

---

#### `chisq_goodness_of_fit`

Chi-square goodness-of-fit test.

```python
ps.chisq_goodness_of_fit(
    observed: Union[pl.Expr, str],
    expected: Union[pl.Expr, str] | None = None,  # None = uniform distribution
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, n: UInt32, expected: List(Float64), residuals: List(Float64)}` (`expected` / `residuals` since 0.11.0)

---

#### `g_test`

G-test (likelihood ratio test) for independence.

```python
ps.g_test(
    data: Union[pl.Expr, str],
    n_rows: int = 2,
    n_cols: int = 2,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, n: UInt32, expected: List(List(Float64))}` (`expected` since 0.11.0)

---

#### `fisher_exact`

Fisher's exact test for 2x2 contingency tables. Reports the *sample* odds ratio
(`ad/bc`) and a Woolf (logit) confidence interval.

```python
ps.fisher_exact(
    a: int, b: int, c: int, d: int,  # 2x2 table cells
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64 (sample odds ratio ad/bc), p_value: Float64, ci_lower: Float64, ci_upper: Float64}`

*New in 0.8.0:* `conf_level` and the trailing `ci_lower`/`ci_upper` fields
(Woolf/logit interval). `statistic`/`p_value` are unchanged in name, order,
and value.

---

#### `fisher_exact_conditional`

*New in 0.8.0.* Fisher's exact test with full R `fisher.test` semantics:
reports the conditional maximum-likelihood estimate of the odds ratio and the
exact conditional confidence interval (one-sided for one-sided
`alternative`), rather than `fisher_exact`'s sample odds ratio + Woolf
interval.

```python
ps.fisher_exact_conditional(
    a: int, b: int, c: int, d: int,  # 2x2 table cells
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64 (conditional MLE odds ratio), p_value: Float64, ci_lower: Float64, ci_upper: Float64}`

---

#### `mcnemar_test`

McNemar's test for paired proportions.

```python
ps.mcnemar_test(
    a: int, b: int, c: int, d: int,  # 2x2 table cells
    correction: bool = False,  # Edwards' continuity correction
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, n: UInt32}`

---

#### `mcnemar_exact`

McNemar's exact test for paired proportions.

```python
ps.mcnemar_exact(
    a: int, b: int, c: int, d: int,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

---

#### `cohen_kappa`

Cohen's Kappa for inter-rater agreement.

```python
ps.cohen_kappa(
    data: Union[pl.Expr, str],  # Flattened confusion matrix
    n_categories: int = 2,
    weighted: bool = False,  # Linear weights
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64 (kappa), statistic: Float64 (z), p_value: Float64, se: Float64, ci_lower: Float64, ci_upper: Float64}`
(changed in 0.11.0: `statistic` used to hold the SE, now in `se`)

---

#### `cramers_v`

Cramer's V for association strength (0 to 1).

```python
ps.cramers_v(
    data: Union[pl.Expr, str],
    n_rows: int = 2,
    n_cols: int = 2,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, se: Float64, ci_lower: Float64, ci_upper: Float64}` (only `estimate` is filled; the rest are NaN)

---

#### `phi_coefficient`

Phi coefficient for 2x2 tables.

```python
ps.phi_coefficient(
    a: int, b: int, c: int, d: int,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, se: Float64, ci_lower: Float64, ci_upper: Float64}` (only `estimate` is filled; the rest are NaN)

---

#### `contingency_coef`

Contingency coefficient (Pearson's C).

```python
ps.contingency_coef(
    data: Union[pl.Expr, str],
    n_rows: int = 2,
    n_cols: int = 2,
) -> pl.Expr
```

**Returns:** `Struct{estimate: Float64, statistic: Float64, p_value: Float64, se: Float64, ci_lower: Float64, ci_upper: Float64}` (only `estimate` is filled; the rest are NaN)

---

### TOST Equivalence Tests

Two One-Sided Tests (TOST) for testing practical equivalence.

#### `tost_t_test_one_sample`

One-sample TOST equivalence test.

```python
ps.tost_t_test_one_sample(
    x: Union[pl.Expr, str],
    mu: float = 0.0,
    bounds_type: str = "symmetric",  # "symmetric", "raw", "cohen_d"
    delta: float = 0.5,              # For symmetric/cohen_d bounds
    lower: float = -0.5,             # For raw bounds
    upper: float = 0.5,              # For raw bounds
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_t_test_two_sample`

Two-sample TOST equivalence test.

```python
ps.tost_t_test_two_sample(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
    pooled: bool = False,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_t_test_paired`

Paired-samples TOST equivalence test.

```python
ps.tost_t_test_paired(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_correlation`

Correlation TOST equivalence test using Fisher's z-transformation.

```python
ps.tost_correlation(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    method: str = "pearson",  # "pearson" or "spearman"
    rho_null: float = 0.0,
    bounds_type: str = "symmetric",
    delta: float = 0.3,
    lower: float = -0.3,
    upper: float = 0.3,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_prop_one`

One-proportion TOST equivalence test.

```python
ps.tost_prop_one(
    successes: int,
    n: int,
    p0: float = 0.5,
    bounds_type: str = "symmetric",
    delta: float = 0.1,
    lower: float = -0.1,
    upper: float = 0.1,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_prop_two`

Two-proportion TOST equivalence test.

```python
ps.tost_prop_two(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
    bounds_type: str = "symmetric",
    delta: float = 0.1,
    lower: float = -0.1,
    upper: float = 0.1,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_wilcoxon_paired`

Wilcoxon paired-samples TOST equivalence test (non-parametric).

```python
ps.tost_wilcoxon_paired(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_wilcoxon_two_sample`

Wilcoxon two-sample TOST equivalence test (non-parametric).

```python
ps.tost_wilcoxon_two_sample(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_bootstrap`

Bootstrap TOST equivalence test.

```python
ps.tost_bootstrap(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    seed: int | None = None,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

---

#### `tost_yuen`

Yuen TOST equivalence test using trimmed means (robust).

```python
ps.tost_yuen(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    trim: float = 0.2,
    bounds_type: str = "symmetric",
    delta: float = 0.5,
    lower: float = -0.5,
    upper: float = 0.5,
    alpha: float = 0.05,
) -> pl.Expr
```

**Returns:** `Struct{estimate, ci_lower, ci_upper, bound_lower, bound_upper, tost_p_value, equivalent, alpha, n, lower_statistic, lower_p_value, upper_statistic, upper_p_value, df}` (the two one-sided tests and `df` since 0.11.0; `df` is NaN for the proportion, Wilcoxon and bootstrap TOSTs)

[↑ Back to top](#table-of-contents)

---

### Survival Analysis

Kaplan-Meier curves and the k-group log-rank test (new in 0.11.0). `event` is boolean or
1 (event) / 0 (censored). Full reference: [Survival Analysis](api/tests/survival.md).

#### `kaplan_meier`

R `survfit(Surv(time, event) ~ 1, conf.type, conf.int)`.

```python
ps.kaplan_meier(time, event, conf_type: str = "log", conf_level: float = 0.95) -> pl.Expr
```

**Returns:** `Struct{time, n_risk, n_event, n_censor, survival, std_err, ci_lower, ci_upper: List, n: UInt32, std_err_log: List}`
(parallel lists, one entry per distinct time). `conf_type` is `"log"`, `"log-log"` or `"plain"`.

#### `log_rank`

R `survdiff(Surv(time, event) ~ group)`.

```python
ps.log_rank(time, event, group) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, df: Float64, p_value: Float64, groups: List(String), n: List(UInt32), observed: List(Float64), expected: List(Float64)}`
(per-group lists in sorted-label order).

[↑ Back to top](#table-of-contents)

---

## Regression Models

### Linear Models

#### `ols`

Ordinary Least Squares regression.

```python
ps.ols(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `ridge`

Ridge regression (L2 regularization).

```python
ps.ridge(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    lambda_: float = 1.0,
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `elastic_net`

Elastic Net regression (L1 + L2 regularization).

```python
ps.elastic_net(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    lambda_: float = 1.0,
    alpha: float = 0.5,  # L1 ratio (0 = Ridge, 1 = Lasso)
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `wls`

Weighted Least Squares regression.

```python
ps.wls(
    y: Union[pl.Expr, str],
    weights: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `rls`

Recursive Least Squares regression (online learning).

```python
ps.rls(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    forgetting_factor: float = 0.99,
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `bls`

Bounded Least Squares regression.

```python
ps.bls(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `nnls`

Non-negative Least Squares (shorthand for `bls` with `lower_bound=0`).

```python
ps.nnls(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [Linear Model Output](#linear-model-output)

---

#### `quantile`

Quantile regression for estimating conditional quantiles (e.g., median).

```python
ps.quantile(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    tau: float = 0.5,            # Quantile to estimate (0.5 = median)
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** `Struct{intercept, coefficients, tau, pseudo_r_squared, check_loss, n_observations}`

---

#### `isotonic`

Isotonic (monotonic) regression for calibration curves and monotone relationships.

```python
ps.isotonic(
    y: Union[pl.Expr, str],
    x: Union[pl.Expr, str],
    increasing: bool = True,     # True = increasing, False = decreasing
) -> pl.Expr
```

**Returns:** `Struct{r_squared, increasing, fitted_values, n_observations}`

---

### Diagnostics

#### `condition_number`

Compute condition number diagnostics to detect multicollinearity in design matrices.

```python
ps.condition_number(
    *x: Union[pl.Expr, str],
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** `Struct{condition_number, condition_number_xtx, singular_values, condition_indices, severity, warning}`

**Interpretation:** `severity` classifies the largest Belsley–Kuh–Welsch condition
index of the column-scaled design (the last entry of `condition_indices`), not the raw
`condition_number` (`kappa(X, exact = TRUE)`); this changed in 0.10.0.
- index < 30: Well-conditioned, numerically stable
- 30 ≤ index < 100: Moderate collinearity
- 100 ≤ index < 1000: High collinearity
- index ≥ 1000: Severe collinearity

---

#### `check_binary_separation`

Detect quasi-separation in binary response data (logistic/probit regression).

```python
ps.check_binary_separation(
    y: Union[pl.Expr, str],      # Binary (0/1)
    *x: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{has_separation, separated_predictors, separation_types, warning}`

**Separation Types:**
- `Complete`: Predictor perfectly divides the classes
- `Quasi`: Nearly perfect separation with 1-2 observations crossing
- `MonotonicResponse`: Each predictor level has all observations in same class

---

#### `check_count_sparsity`

Detect sparsity-induced separation in count data (Poisson/NegBin regression).

```python
ps.check_count_sparsity(
    y: Union[pl.Expr, str],      # Non-negative counts
    *x: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{has_separation, separated_predictors, separation_types, warning}`

---

### GLM Models

All GLM models support optional Ridge regularization via the `lambda_` parameter.

#### `logistic`

Logistic regression for binary classification.

```python
ps.logistic(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

#### `poisson`

Poisson regression for count data.

```python
ps.poisson(
    y: Union[pl.Expr, str],  # Non-negative counts
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

#### `negative_binomial`

Negative Binomial regression for overdispersed count data.

```python
ps.negative_binomial(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    theta: float | None = None,  # Dispersion; None = estimate
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

#### `tweedie`

Tweedie GLM for flexible variance structures.

```python
ps.tweedie(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    var_power: float = 1.5,      # 0=Gaussian, 1=Poisson, 2=Gamma, 3=InvGaussian
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

#### `probit`

Probit regression for binary classification.

```python
ps.probit(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

#### `cloglog`

Complementary log-log regression for binary classification.

```python
ps.cloglog(
    y: Union[pl.Expr, str],  # Binary (0/1)
    *x: Union[pl.Expr, str],
    lambda_: float = 0.0,        # L2 (Ridge) regularization strength
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [GLM Output](#glm-output)

---

### Augmented Linear Model (ALM)

Flexible regression supporting 24+ distributions.

```python
ps.alm(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    distribution: str = "normal",
    with_intercept: bool = True,
) -> pl.Expr
```

**Supported distributions:**

| Category | Distributions |
|----------|---------------|
| Continuous | `normal`, `laplace`, `student_t`, `logistic` |
| Positive | `lognormal`, `loglaplace`, `gamma`, `inverse_gaussian`, `exponential` |
| Bounded (0,1) | `beta` |
| Count | `poisson`, `negative_binomial`, `binomial`, `geometric` |

**Returns:** See [ALM Output](#alm-output)

---

### Dynamic Linear Model (LmDynamic)

Time-varying coefficient regression using information criterion-weighted model averaging with optional LOWESS smoothing.

#### `lm_dynamic`

```python
ps.lm_dynamic(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    ic: str = "aicc",              # "aic", "aicc", "bic"
    distribution: str = "normal",  # "normal", "laplace", "student_t", etc.
    lowess_span: float = 0.3,      # LOWESS smoothing span (0.05-1.0)
    max_models: int = 4096,        # Max candidate models (all 2^p subsets; p <= 12)
    with_intercept: bool = True,
) -> pl.Expr
```

**Returns:** See [LmDynamic Output](#lmdynamic-output)

**Example:**

```python
# Fit dynamic model per group
df.group_by("group").agg(
    ps.lm_dynamic("y", "x1", "x2", lowess_span=0.3).alias("model")
).unnest("model")
```

---

### Demand Classification (AID)

Automatic Identification of Demand patterns with anomaly detection.

> **Reference:** Svetunkov, I. & Sroginis, A. (2025). *Why do zeroes happen? A model-based approach for demand classification*. [arXiv:2504.05894](https://arxiv.org/abs/2504.05894)

#### `aid`

Classifies demand time series as regular or intermittent, fits the best distribution, and detects anomalies.

```python
ps.aid(
    y: Union[pl.Expr, str],
    intermittent_threshold: float = 0.3,  # Zero proportion threshold
) -> pl.Expr
```

**Returns:** See [AID Output](#aid-output)

**Example:**

```python
# Classify demand per SKU
df.group_by("sku").agg(
    ps.aid("demand").alias("classification")
).unnest("classification")
```

---

#### `aid_anomalies`

Returns per-observation anomaly flags. Use with `.over()` to add anomaly columns to the original DataFrame.

```python
ps.aid_anomalies(
    y: Union[pl.Expr, str],
    intermittent_threshold: float = 0.3,
) -> pl.Expr
```

**Returns:** `Struct{stockout: Boolean, new_product: Boolean, obsolete_product: Boolean, high_outlier: Boolean, low_outlier: Boolean}` per row

**Anomaly Types:**

| Type | Description |
|------|-------------|
| `stockout` | Unexpected zero in otherwise positive demand |
| `new_product` | Leading zeros pattern (product launch) |
| `obsolete_product` | Trailing zeros pattern (product phase-out) |
| `high_outlier` | Unusually high demand value |
| `low_outlier` | Unusually low demand value |

**Example:**

```python
# Add per-row anomaly flags
result = df.with_columns(
    ps.aid_anomalies("demand").over("sku").alias("anomalies")
).unnest("anomalies")

# Filter to flagged observations
result.filter(pl.col("high_outlier") | pl.col("stockout"))
```

---

### Formula Syntax

Formula-based regression using R-style syntax. Supports polynomial and interaction effects that are computed per-group with `group_by`/`over`.

> **Note:** Unlike R, the intercept is controlled via the `with_intercept` parameter, not in the formula. R's `y ~ x - 1` or `y ~ 0 + x` syntax for removing the intercept is not supported. Use `with_intercept=False` instead.

#### Supported Formula Syntax

| Pattern | Example | Expansion |
|---------|---------|-----------|
| Main effects | `y ~ x1 + x2` | Two variables |
| Interaction only | `y ~ x1:x2` | Product term |
| Full crossing | `y ~ x1 * x2` | `x1 + x2 + x1:x2` |
| Polynomial (centered) | `y ~ poly(x, 2)` | Centered x, x^2 |
| Polynomial (raw) | `y ~ poly(x, 2, raw=True)` | x, x^2 |
| Explicit transform | `y ~ I(x^2)` | x squared |

#### Formula Functions

All regression models have a `*_formula` variant:

```python
ps.ols_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.ridge_formula(formula: str, lambda_: float = 1.0, with_intercept: bool = True) -> pl.Expr
ps.elastic_net_formula(formula: str, lambda_: float = 1.0, alpha: float = 0.5, with_intercept: bool = True) -> pl.Expr
ps.wls_formula(formula: str, weights: Union[pl.Expr, str], with_intercept: bool = True) -> pl.Expr
ps.rls_formula(formula: str, forgetting_factor: float = 0.99, with_intercept: bool = True) -> pl.Expr
ps.bls_formula(formula: str, lower_bound: float | None = None, upper_bound: float | None = None, with_intercept: bool = True) -> pl.Expr
ps.nnls_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.logistic_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.poisson_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.negative_binomial_formula(formula: str, theta: float | None = None, with_intercept: bool = True) -> pl.Expr
ps.tweedie_formula(formula: str, var_power: float = 1.5, with_intercept: bool = True) -> pl.Expr
ps.probit_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.cloglog_formula(formula: str, with_intercept: bool = True) -> pl.Expr
ps.alm_formula(formula: str, distribution: str = "normal", with_intercept: bool = True) -> pl.Expr
```

**Example:**

```python
# Polynomial regression per group
df.group_by("group").agg(
    ps.ols_formula("y ~ poly(x, 2)").alias("model")
)

# Full interaction model
df.group_by("group").agg(
    ps.ols_formula("y ~ x1 * x2").alias("model")
)
```

---

### Summary Functions

Return coefficient statistics in tidy format (like R's `broom::tidy`).

```python
ps.ols_summary(y, *x, with_intercept=True) -> pl.Expr
ps.ridge_summary(y, *x, lambda_=1.0, with_intercept=True) -> pl.Expr
ps.elastic_net_summary(y, *x, lambda_=1.0, alpha=0.5, with_intercept=True) -> pl.Expr
ps.wls_summary(y, weights, *x, with_intercept=True) -> pl.Expr
ps.rls_summary(y, *x, forgetting_factor=0.99, with_intercept=True) -> pl.Expr
ps.bls_summary(y, *x, lower_bound=None, upper_bound=None, with_intercept=True) -> pl.Expr
ps.logistic_summary(y, *x, with_intercept=True) -> pl.Expr
ps.poisson_summary(y, *x, with_intercept=True) -> pl.Expr
ps.negative_binomial_summary(y, *x, theta=None, with_intercept=True) -> pl.Expr
ps.tweedie_summary(y, *x, var_power=1.5, with_intercept=True) -> pl.Expr
ps.probit_summary(y, *x, with_intercept=True) -> pl.Expr
ps.cloglog_summary(y, *x, with_intercept=True) -> pl.Expr
ps.alm_summary(y, *x, distribution="normal", with_intercept=True) -> pl.Expr
```

Formula variants also available: `ps.ols_formula_summary(formula, ...)`, etc.

**Returns:** `List[Struct{term: String, estimate: Float64, std_error: Float64, statistic: Float64, p_value: Float64}]`

**Example:**

```python
df.group_by("group").agg(
    ps.ols_summary("y", "x1", "x2").alias("coef")
).explode("coef").unnest("coef")
```

---

### Prediction Functions

Return per-row predictions with optional confidence/prediction intervals.

```python
ps.ols_predict(
    y: Union[pl.Expr, str],
    *x: Union[pl.Expr, str],
    add_intercept: bool = True,
    interval: str | None = None,  # None, "confidence", "prediction"
    level: float = 0.95,
    null_policy: str = "drop",    # "drop", "drop_y_zero_x"
) -> pl.Expr
```

Available for all models: `ols_predict`, `ridge_predict`, `elastic_net_predict`, `wls_predict`, `rls_predict`, `bls_predict`, `nnls_predict`, `logistic_predict`, `poisson_predict`, `negative_binomial_predict`, `tweedie_predict`, `probit_predict`, `cloglog_predict`, `alm_predict`.

Formula variants also available: `ps.ols_formula_predict(formula, ...)`, etc.

**Returns:** `Struct{prediction: Float64, lower: Float64, upper: Float64}`

**Example:**

```python
# Per-group predictions with intervals
df.with_columns(
    ps.ols_predict("y", "x1", "x2", interval="prediction", level=0.95)
        .over("group").alias("pred")
).unnest("pred")
```

[↑ Back to top](#table-of-contents)

---

## Model Classes

For users who need direct model access outside of Polars expressions.

### Linear Model Classes

```python
from polars_statistics import OLS, Ridge, ElasticNet, WLS, RLS, BLS, Quantile, Isotonic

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

# Predict
predictions = model.predict(X_new)
```

| Class | Parameters |
|-------|------------|
| `OLS` | `with_intercept`, `compute_inference` |
| `Ridge` | `lambda_`, `with_intercept`, `compute_inference` |
| `ElasticNet` | `lambda_`, `alpha`, `with_intercept`, `compute_inference` |
| `WLS` | `with_intercept`, `compute_inference` |
| `RLS` | `forgetting_factor`, `with_intercept` |
| `BLS` | `lower_bound`, `upper_bound`, `with_intercept` |
| `Quantile` | `tau`, `with_intercept` |
| `Isotonic` | `increasing` |
| `MomentAccumulator` *(new 0.6.0)* | `n_features`, `with_intercept` |
| `TheilSen` *(new 0.6.0)* | `with_intercept`, `max_iter`, `tol` |
| `RANSAC` *(new 0.6.0)* | `min_samples`, `residual_threshold`, `max_iter`, `seed`, `with_intercept` |
| `BayesianRidge` *(new 0.6.0)* | `max_iter`, `tol`, `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`, `with_intercept` |
| `ARD` *(new 0.6.0)* | `max_iter`, `tol`, `threshold_lambda`, `with_intercept` |
| `LARS` *(new 0.6.0)* | `n_nonzero_coefs`, `with_intercept` |
| `PassiveAggressive` *(new 0.6.0)* | `C`, `epsilon`, `variant`, `max_iter`, `seed`, `with_intercept` |

---

### GLM Model Classes

```python
from polars_statistics import Logistic, Poisson, NegativeBinomial, Tweedie, Probit, Cloglog

model = Logistic(with_intercept=True)
model.fit(X, y)

# Predict
predictions = model.predict(X_new)
probs = model.predict_proba(X_new)  # For classification models
```

| Class | Parameters |
|-------|------------|
| `Logistic` | `lambda_`, `with_intercept` |
| `Poisson` | `lambda_`, `with_intercept` |
| `NegativeBinomial` | `theta`, `estimate_theta`, `lambda_`, `with_intercept` |
| `Tweedie` | `var_power`, `lambda_`, `with_intercept` |
| `Probit` | `lambda_`, `with_intercept` |
| `Cloglog` | `lambda_`, `with_intercept` |
| `Gamma` *(new 0.6.0)* | `lambda_`, `with_intercept` |
| `GLMM` *(new 0.6.0)* | `family`, `link`, `with_intercept`, `max_iter`, `tol` |
| `PSpline` *(new 0.6.0)* | `n_basis`, `penalty_order`, `lambda_` (`None` = GCV) |

---

### ALM Class

```python
from polars_statistics import ALM

# Factory methods
model = ALM.normal()
model = ALM.laplace()
model = ALM.student_t(df=5.0)
model = ALM.gamma()
model = ALM.poisson()

# Or direct construction
model = ALM(
    distribution="inverse_gaussian",
    link="inverse",
    with_intercept=True,
    compute_inference=True,
)

model.fit(X, y)
print(model.log_likelihood, model.aic, model.bic)
```

---

### LmDynamic Class

Dynamic linear model with time-varying coefficients.

```python
from polars_statistics import LmDynamic

model = LmDynamic(
    ic="aicc",                # "aic", "aicc", "bic"
    distribution="normal",   # Error distribution
    lowess_span=0.3,         # Smoothing span (0.05-1.0), None to disable
    max_models=4096,         # Max candidate models
    with_intercept=True,
)

model.fit(X, y)

# Properties
model.coefficients           # np.ndarray - final coefficients
model.intercept              # float or None
model.r_squared              # float
model.dynamic_coefficients   # np.ndarray (n_obs x n_coef) - time-varying coefficients
model.model_weights          # np.ndarray (n_obs x n_models) - raw IC weights
model.smoothed_weights       # np.ndarray or None - LOWESS smoothed weights
model.pointwise_ic           # np.ndarray (n_obs x n_models) - per-observation IC values

# Predict
predictions = model.predict(X_new)
```

---

### Aid Class

Automatic Identification of Demand patterns.

```python
from polars_statistics import Aid

classifier = Aid(
    intermittent_threshold=0.3,  # Zero proportion threshold
    ic="aicc",                   # "aic", "aicc", "bic"
)

result = classifier.classify(y)  # y: 1D numpy array

# AidResult properties
result.demand_type        # str: "regular" or "intermittent"
result.distribution       # str: best-fit distribution name
result.is_fractional      # bool: whether data has fractional values
result.mean               # float: estimated mean
result.variance           # float: estimated variance
result.zero_proportion    # float: proportion of zeros
result.n_observations     # int: number of observations
result.anomalies          # list[str]: per-observation anomaly flags
result.ic_values          # dict: IC values for each candidate distribution

# Convenience methods
result.is_regular()           # bool
result.is_intermittent()      # bool
result.has_stockouts()        # bool
result.is_new_product()       # bool (leading zeros pattern)
result.is_obsolete_product()  # bool (trailing zeros pattern)
result.anomaly_counts()       # dict: counts by anomaly type
```

**Supported Distributions:**

| Category | Distributions |
|----------|---------------|
| Count | `poisson`, `negative_binomial`, `geometric` |
| Continuous | `normal`, `gamma`, `lognormal`, `rectified_normal` |

---

### Test Model Classes

Statistical tests available as model classes with `.fit()`, `.statistic`, `.p_value`, and `.summary()` methods.

#### Parametric Test Classes

```python
from polars_statistics import TTestInd, TTestPaired, BrownForsythe, YuenTest

# Independent samples t-test
test = TTestInd(alternative="two-sided", equal_var=False)
test.fit(x, y)
print(test.statistic, test.p_value)
print(test.summary())

# Paired samples t-test
test = TTestPaired(alternative="two-sided")
test.fit(before, after)

# Brown-Forsythe test for variance equality
test = BrownForsythe().fit(x, y)

# Yuen's trimmed mean test
test = YuenTest(trim=0.2).fit(x, y)
```

| Class | Parameters | Input |
|-------|------------|-------|
| `TTestInd` | `alternative`, `equal_var` | `fit(x, y)` |
| `TTestPaired` | `alternative` | `fit(x, y)` |
| `BrownForsythe` | - | `fit(x, y)` |
| `YuenTest` | `trim` | `fit(x, y)` |

---

#### Non-Parametric Test Classes

```python
from polars_statistics import MannWhitneyU, WilcoxonSignedRank, KruskalWallis, BrunnerMunzel

# Mann-Whitney U test
test = MannWhitneyU().fit(x, y)

# Wilcoxon signed-rank test (paired)
test = WilcoxonSignedRank().fit(before, after)

# Kruskal-Wallis H test (multiple groups)
test = KruskalWallis().fit(g1, g2, g3)

# Brunner-Munzel test
test = BrunnerMunzel(alternative="two-sided").fit(x, y)
```

| Class | Parameters | Input |
|-------|------------|-------|
| `MannWhitneyU` | - | `fit(x, y)` |
| `WilcoxonSignedRank` | - | `fit(x, y)` |
| `KruskalWallis` | - | `fit(*groups)` |
| `BrunnerMunzel` | `alternative` | `fit(x, y)` |

---

#### Distributional Test Classes

```python
from polars_statistics import ShapiroWilk, DAgostino

# Shapiro-Wilk normality test
test = ShapiroWilk().fit(x)
print(test.statistic, test.p_value)

# D'Agostino-Pearson normality test
test = DAgostino().fit(x)
```

| Class | Parameters | Input |
|-------|------------|-------|
| `ShapiroWilk` | - | `fit(x)` |
| `DAgostino` | - | `fit(x)` |

---

#### Test Class Properties and Methods

All test classes share these common properties and methods:

```python
test.is_fitted()    # bool: Check if test has been performed
test.statistic      # float: Test statistic value
test.p_value        # float: P-value
test.summary()      # str: Formatted summary of results
```

**Example summary output:**

```
Independent Samples T-Test
==========================

Test statistic:       -2.3412
P-value:           2.1400e-02
Alternative:        two-sided
Equal variance:         False (Welch's t)
Sample sizes:    n1=50, n2=50

Result: Reject H0 at alpha=0.05
```

[↑ Back to top](#table-of-contents)

---

## Bootstrap Methods

```python
from polars_statistics import StationaryBootstrap, CircularBlockBootstrap

# Stationary bootstrap (random block lengths)
bootstrap = StationaryBootstrap(expected_block_length=5.0, seed=42)
samples = bootstrap.samples(data, n_samples=1000)

# Circular block bootstrap (fixed block length)
cbb = CircularBlockBootstrap(block_length=10, seed=42)
samples = cbb.samples(data, n_samples=1000)
```

[↑ Back to top](#table-of-contents)

---

## Output Structures

### Linear Model Output

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    r_squared: Float64,
    adj_r_squared: Float64,
    mse: Float64,
    rmse: Float64,
    f_statistic: Float64,
    f_pvalue: Float64,
    aic: Float64,
    bic: Float64,
    n_observations: UInt32,
}
```

### Quantile Regression Output

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    tau: Float64,
    pseudo_r_squared: Float64,
    check_loss: Float64,
    n_observations: UInt32,
}
```

### Isotonic Regression Output

```
Struct {
    r_squared: Float64,
    increasing: Boolean,
    fitted_values: List[Float64],
    n_observations: UInt32,
}
```

### Condition Number Output

```
Struct {
    condition_number: Float64,
    condition_number_xtx: Float64,
    singular_values: List[Float64],
    condition_indices: List[Float64],
    severity: String,           # "WellConditioned", "Moderate", "High", "Severe"
    warning: String,
}
```

### Separation Check Output

```
Struct {
    has_separation: Boolean,
    separated_predictors: List[UInt32],
    separation_types: List[String],  # "Complete", "Quasi", "MonotonicResponse"
    warning: String,
}
```

### GLM Output

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    deviance: Float64,
    null_deviance: Float64,
    aic: Float64,
    bic: Float64,
    n_observations: UInt32,
}
```

### ALM Output

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    aic: Float64,
    bic: Float64,
    log_likelihood: Float64,
    n_observations: UInt32,
}
```

### LmDynamic Output

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    r_squared: Float64,
    adj_r_squared: Float64,
    mse: Float64,
    rmse: Float64,
    n_observations: UInt32,
}
```

### AID Output

```
Struct {
    demand_type: String,           # "regular" or "intermittent"
    is_intermittent: Boolean,
    is_fractional: Boolean,
    distribution: String,          # Best-fit distribution name
    mean: Float64,
    variance: Float64,
    zero_proportion: Float64,
    n_observations: UInt32,
    has_stockouts: Boolean,
    is_new_product: Boolean,
    is_obsolete_product: Boolean,
    stockout_count: UInt32,
    new_product_count: UInt32,
    obsolete_product_count: UInt32,
    high_outlier_count: UInt32,
    low_outlier_count: UInt32,
}
```

### AID Anomalies Output

Per-row struct (use with `.over()` and `.unnest()`):

```
Struct {
    stockout: Boolean,
    new_product: Boolean,
    obsolete_product: Boolean,
    high_outlier: Boolean,
    low_outlier: Boolean,
}
```

### Summary Output

```
List[Struct {
    term: String,
    estimate: Float64,
    std_error: Float64,
    statistic: Float64,
    p_value: Float64,
}]
```

### Prediction Output

```
Struct {
    prediction: Float64,
    lower: Float64,
    upper: Float64,
}
```

[↑ Back to top](#table-of-contents)

---

## Performance Notes

- **Rust-powered**: All computations in Rust via [faer](https://github.com/sarah-ek/faer-rs) linear algebra
- **Zero-copy**: Direct memory sharing between Python and Rust
- **Parallelization**: Automatic for `group_by` operations
- **SIMD**: Optimized statistical computations

[↑ Back to top](#table-of-contents)

---

## See Also

- [README](https://github.com/DataZooDE/polars-statistics#readme) - Quick start guide
- [Polars Documentation](https://docs.pola.rs/)
- [faer](https://github.com/sarah-ek/faer-rs) - Linear algebra backend

[↑ Back to top](#table-of-contents)
