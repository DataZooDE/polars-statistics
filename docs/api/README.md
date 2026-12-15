# polars-statistics API Reference

Complete API documentation for polars-statistics.

## Quick Links

| Category | Description |
|----------|-------------|
| [Conventions](conventions.md) | API patterns, column references, return types |
| **Statistical Tests** | |
| [Parametric Tests](tests/parametric.md) | t-tests (incl. one-sample `ttest_1samp`), Brown-Forsythe, Yuen, one_way_anova, two_way_anova, repeated_measures_anova |
| [Non-Parametric Tests](tests/nonparametric.md) | Mann-Whitney, Wilcoxon, Kruskal-Wallis, Brunner-Munzel; two-/k-sample distribution tests `ks_test_2sample`, `ad_test_ksamp`, `cvm_test_2sample`, `epps_singleton_test` |
| [Post-hoc Tests & Multiple Comparisons](tests/posthoc.md) | `tukey_hsd`, `pairwise_t_test`, `dunn_test`, `p_adjust`, `ptukey`, `qtukey` |
| [Distributional Tests](tests/distributional.md) | Shapiro-Wilk, D'Agostino, Jarque-Bera normality tests |
| [Forecast Tests](tests/forecast.md) | Diebold-Mariano, Clark-West, SPA (incl. `p_value_lower`), MCS (per-model `mcs_p_values`, `elimination_order`, `bootstrap_method`), MMD (`mmd_test`, multivariate `mmd_test_nd`, four kernels), Wasserstein (`wasserstein_distance`, `wasserstein_test`) and other modern distribution tests |
| [Time-Series Diagnostics](tests/timeseries.md) | `acf`, `pacf`, `ljung_box`, `box_pierce`, `durbin_watson_test` |
| [Survival Analysis](tests/survival.md) | Kaplan-Meier curves (`kaplan_meier`) and the k-group log-rank test (`log_rank`) |
| [Model Evaluation](tests/evaluation.md) | ROC / PR / calibration curves, AUC (with its random-classifier p-value), Brier, log-loss, classification / regression / ranking metric suites, and Harrell's accuracy indexes (`concordance`, `rcorr_cens`, `lrm_stats`, `val_prob`) |
| [Data Drift](tests/drift.md) | Reference-vs-current drift: PSI, Kullback-Leibler, Jensen-Shannon, Hellinger, TVD / z / chi-squared / G drift tests, evidently's per-column `column_drift` (18 tests, automatic choice), `dataset_drift` and `drift_report` |
| [Model Monitoring](tests/monitoring.md) | Fitted-reference monitoring: isotonic / Platt `calibrate`, PCA scores and reconstructions, NannyML's reconstruction drift (`reconstruction_error`), `threshold_band` / `threshold_alert`, CBPE (`cbpe_estimate`) and `realized_performance`; embedding drift (distance, ratio, MMD) |
| [Correlation Tests](tests/correlation.md) | Pearson, Spearman, Kendall, distance correlation, partial correlation, icc (matrix-input) |
| [Categorical Tests](tests/categorical.md) | Chi-square (with `expected` / Pearson `residuals`), Fisher exact (incl. conditional), McNemar, Cohen's Kappa and association measures (z `statistic`, `se`, CI) |
| [TOST Equivalence](tests/tost.md) | Two One-Sided Tests for equivalence |
| [Effect Sizes & Bootstrap CIs](tests/effect-sizes.md) | Cohen's d, rank-biserial, percentile bootstrap CIs (IID, stationary, circular- or moving-block resampling) |
| **Regression** | |
| [Linear Models](regression/linear.md) | OLS, Ridge, Elastic Net, WLS, RLS, BLS, NNLS, Quantile, Isotonic |
| [GLM Models](regression/glm.md) | Logistic, Poisson, Negative Binomial, Tweedie, Gamma, Probit, Cloglog |
| [Penalized GLM](regression/penalized-glm.md) | Family-generic penalized GLM with priors (Poisson, Binomial, Logistic, Negative Binomial, Gamma, Tweedie) |
| [Survival Regression (AFT, Cox PH)](regression/survival.md) | Accelerated failure time survival regression (Weibull, log-normal, log-logistic, exponential) and Cox proportional hazards (`coxph`, `cox_zph`) |
| [Ordinal & Multi-class](regression/ordinal.md) | Cumulative link models (`ordinal`, as `rms::orm` / `MASS::polr`), the continuation-ratio model (`continuation_ratio`) and multinomial logistic regression (`multinomial_logistic`) |
| [GLS](regression/gls.md) | Generalized least squares for longitudinal data (`gls`, as `nlme::gls`: AR(1), CAR(1), compound symmetry, spatial, unstructured; varIdent / varPower / varExp) |
| [Causal Mediation](regression/mediation.md) | `mediate` (ACME / ADE / total / proportion mediated, as `mediation::mediate`) |
| [ALM](regression/alm.md) | Augmented Linear Model (24+ distributions) |
| [Dynamic Models](regression/dynamic.md) | LmDynamic time-varying coefficients |
| [Demand Classification](regression/aid.md) | AID demand patterns and anomaly detection |
| [Formula Syntax](regression/formula.md) | R-style formulas with interactions and polynomials |
| [Summary & Predict](regression/summary-predict.md) | Coefficient tables, prediction intervals and prediction standard errors (`*_predict(se=True)`); quantile regression inference (`quantile_summary(se=)`, `quantile_process`) |
| [Diagnostics](regression/diagnostics.md) | Condition number, `variance_decomposition` (Belsley–Kuh–Welsch), quasi-separation detection (`check_binary_separation`, exact `detect_separation`), `augment` per-observation diagnostics (incl. leave-one-out / PRESS), gamma_* GLM diagnostics |
| [Model Comparison & Heteroskedasticity](regression/inference.md) | `nested_f_test`, `anova_table` (type I / II), `breusch_pagan`, `white_test`; GLM `lr_test`, `glm_score_test`, `profile_confint`, `wald_test` |
| [Empirical-Bayes Shrinkage](regression/shrinkage.md) | `eb_shrink` — random-effects meta-analytic shrinkage toward a pooled mean |
| **Model Classes** | |
| [Linear Model Classes](classes/linear.md) | OLS, Ridge, ElasticNet, WLS, RLS, BLS, Quantile, Isotonic, TheilSen, RANSAC, BayesianRidge, ARD, LARS, PassiveAggressive, MomentAccumulator — every class exposes `model_info`; `OLS`/`WLS` add `.augment()`, `predict_se`, `vcov`/`hc_vcov`/`cluster_vcov`, `partial_residuals`, `added_variable`, `press`; `Ridge.loo`; `BayesianRidge`/`ARD` `credible_intervals`, `predict_std` |
| [GLM Model Classes](classes/glm.md) | Logistic, Poisson, NegativeBinomial, Tweedie, Probit, Cloglog, Gamma, PenalizedGLM, GLMM, PSpline — every class exposes `model_info`; GLMM adds negative-binomial/Gamma/Tweedie families, offsets, per-factor random slopes and Satterthwaite inference; `Logistic`/`Probit`/`Cloglog`/`Poisson`/`NegativeBinomial`/`Tweedie`/`Gamma` add `predict_se`; `Poisson(estimate_dispersion=True)`; `PSpline.lambda_` |
| [Survival model classes](classes/survival.md) | AFT (accelerated failure time survival regression), CoxPH (Cox proportional hazards) |
| [Ordinal & multi-class classes](classes/ordinal.md) | Ordinal, ContinuationRatio, MultinomialLogistic |
| [GLS & mediation classes](classes/gls.md) | GLS, Mediation |
| [ALM Class](classes/alm.md) | Augmented Linear Model class |
| [LmDynamic Class](classes/dynamic.md) | Dynamic linear model class |
| [Aid Class](classes/aid.md) | Demand classification class |
| [Test Classes](classes/tests.md) | Statistical test classes |
| [Bootstrap Classes](classes/bootstrap.md) | Stationary, circular block and moving block bootstrap |
| [Monitoring Classes](classes/monitoring.md) | IsotonicCalibrator, PlattCalibrator, PCA, ReconstructionDrift, CBPE — fit a reference once, apply it per chunk; `to_dict` / `from_dict` persistence |
| **Reference** | |
| [Output Structures](outputs.md) | All return type definitions |

## Installation

```bash
pip install polars-statistics
```

## Basic Usage

All functions work as Polars expressions:

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "group": ["A"] * 50 + ["B"] * 50,
    "y": [...],
    "x1": [...],
})

# Run regression per group
result = df.group_by("group").agg(
    ps.ols("y", "x1").alias("model")
)

# Extract results
result.with_columns(
    pl.col("model").struct.field("r_squared"),
)
```

## See Also

- [README](https://github.com/DataZooDE/polars-statistics#readme) - Quick start guide
- [Polars Documentation](https://docs.pola.rs/)
