# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.15.0] - 2026-12-18

The rms toolkit, phase 2: term-level inference, effects, nomograms, penalized models and
resampling validation. The backing crates are unchanged (`anofox-statistics` 0.10.1,
`anofox-regression` 0.12.2).

### Added

#### Term tests (rms)

New page: [Term Tests: Wald ANOVA & fastbw](docs/api/regression/rms-anova.md).

- **`wald_anova`**, as `rms::anova`: Wald chunk tests per term, including the
  `Factor+Higher Order Factors`, `Nonlinear`, interaction and total rows. As an
  expression it fits OLS (F tests and partial sums of squares) or a logistic model per
  group; `wald_anova_from_fit` takes any fit's coefficients and covariance.
- **`fastbw`**, as `rms::fastbw`: backward step-down on whole terms, by AIC or p-value,
  residual or individual. Also as `fastbw_from_fit`, with any number of intercepts.
- Validated against the upstream `anova_validation.rs` and `fastbw_validation.rs` fixtures
  (rms 8.1.1).

#### Effects (rms)

New page: [Effects, Contrasts, Predict & Nomogram](docs/api/regression/rms-effects.md).

- **`rms_summary`**, as `summary.rms`: inter-quartile-range effects of numeric predictors
  and level effects of categorical ones at the `datadist` limits, with odds ratios for
  logistic models.
- **`rms_contrast`**, as `contrast.rms`: the difference of the linear predictor between
  two settings, or a double difference across an interacting predictor.
- **`rms_predict`**, as `Predict`: partial-effect curves with pointwise or simultaneous
  confidence bands.
- **`rms_nomogram`**, as `nomogram`: points axes, the total-points and linear-predictor
  axes, and a probability (`fun="plogis"`) or exp axis, in long form; also
  `rms_nomogram_from_fit` for any fit's coefficients. Main-effects models only. Validated
  against the upstream `nomogram_validation.rs` fixture.
- Each fits OLS or a logistic model per group, with linear, `rcs()`, `lsp()` and `cat()`
  predictors and their two-way interactions (including `%ia%`). Validated against the
  upstream `effects_validation.rs` fixture (rms 8.1.1).
- `Terms.with_knots(df)` freezes data-driven spline knots, for new rows or one set of knots
  across groups.

#### Penalized models (rms)

New page: [Penalized Models & pentrace](docs/api/regression/rms-penalty.md).

- **`rms_penalized`**, as `ols(penalty =)` / `lrm(penalty =)`: a ridge penalty scaled by
  each column's variance (`Penalty.matrix`), with separate strengths for simple, nonlinear,
  interaction and nonlinear-interaction columns, and categorical terms shrunk towards their
  mean effect. Returns the coefficients, penalized and sandwich standard errors, effective
  d.f. in total and per term, LR χ² and AIC.
- **`pentrace`**, as `rms::pentrace`: penalized fits over a grid of penalties
  (`complex.more`), with effective d.f., LR χ², AIC, BIC and corrected AIC per row and the
  best row by the chosen criterion.
- Validated against the upstream `pentrace_validation.rs` fixture (rms 8.1.1).

#### Validation (rms)

New page: [Validation, Calibration & bootcov](docs/api/regression/rms-validation.md).

- **`rms_validate`**, as `validate`: optimism-corrected performance indexes (logistic: Dxy,
  R², intercept, slope, Emax, D, U, Q, B, g, gp; OLS: R², MSE, g, intercept, slope) by the
  optimism bootstrap, cross-validation or the .632 bootstrap.
- **`rms_calibrate`**, as `calibrate`: apparent and optimism-corrected calibration curves
  with their error summaries.
- **`rms_calibrate_cph`**, as `calibrate.cph(cmethod = "KM")`: calibration of a Cox model's
  predicted survival at a time point.
- **`rms_bootcov`**, as `bootcov`: bootstrap covariance and percentile intervals of the
  coefficients, resampling rows or whole clusters.
- Resamples come from a seed or from explicit row indices; the upstream
  `validate_validation.rs`, `calibrate_cph_validation.rs` and `bootcov_validation.rs`
  fixtures (rms 8.1.1) are replayed exactly.

#### Formula terms

- Spline interactions: `rcs(x, 4) * z`, `rcs(x, 4):z`, `rcs(x, 4) * rcs(z, 3)`, and rms's
  restricted interaction `rcs(x, 4) %ia% rcs(z, 3)`. Columns follow anofox-regression's
  `TermMap` order.
- Categorical terms `cat(g, c(1, 2, 3))` / `cat(g, c("a", "b"))`: treatment-coded
  indicators named `g=2`, `g=3`, with the first level as the reference.
- `Terms.rms_kwargs()`, and the `TermInfo` fields `interaction_of` (parent term names) and
  `restricted`.

### Changed

- A term that appears twice in a formula (`a * b + a`) is now kept once, as in R. Before,
  `ps.terms` raised and the `*_formula` builders fitted the column twice.

## [0.14.1] - 2026-12-16

### Fixed

- `import polars_statistics` failed with `ModuleNotFoundError: numpy` when numpy was not
  installed (since 0.11.0). numpy is an optional extra (`polars-statistics[numpy]`):
  `wald_test` now imports it when called and says how to install it if it is missing.
  CI now checks that the built wheel imports and runs without numpy.

## [0.14.0] - 2026-12-16

0.12.0 and 0.13.0 were not published; their work ships in this release. The backing
crates are unchanged (`anofox-statistics` 0.10.1, `anofox-regression` 0.12.2).

### Added

#### Evaluation

New page: [Model Evaluation](docs/api/tests/evaluation.md).

- **Binary classification scores** (anofox-statistics 0.10.1 `classification`), validated
  against pROC and scikit-learn: `auc` (struct with `dxy`, class counts and the exact
  random-classifier `p_value`; case weights switch to `Hmisc::somers2`), `brier_score`
  (weighted: the rms Brier) and `log_loss`.
- **Curves:** `roc_curve` (`drop_intermediate=`), `pr_curve` and `calibration_curve`
  (`n_bins=`, Wilson `conf_level=`) as parallel list fields.
- **AUC null distribution:** the elementwise `auc_null_quantile` (R `qwilcox`) and
  `auc_null_p_value`.
- **Binary labels** are boolean or 0 / 1, or any encoding with `pos_label=`.
- **Metric suites** (anofox-statistics 0.10.1 `metrics`), validated against
  scikit-learn, yardstick and evidently: `confusion_matrix`, `classification_metrics`
  (`average="binary" | "macro" | "micro" | "weighted"`, `pos_label=`, `zero_division=`),
  `regression_metrics`, `ndcg_at_k` and `ranking_metrics` (NDCG, MAP, MRR, precision,
  recall, hit rate at k).
- **Harrell's predictive accuracy indexes** (anofox-regression 0.12.2
  `diagnostics::accuracy`), validated against Hmisc, rms and survival: `concordance`
  (C, Dxy, gamma, tau-a, pair counts; weights), `rcorr_cens`, `lrm_stats`, `val_prob`,
  `gini_md`, `effective_sample_size`, `r2_measures` and `nagelkerke_r2`.

#### Drift

New page: [Data Drift](docs/api/tests/drift.md).

- **Binned divergences** between a reference and a current sample: `psi`,
  `kl_divergence`, `jensen_shannon` (distance plus divergence) and `hellinger`.
  - Numeric samples (evidently's `auto` bins, Sturges, reference-quantile or per-value
    bins), label columns, or pre-binned proportions (`proportions=True`).
  - Evidently's or a constant zero fill, and a log base; `binned_proportions` returns
    the common bins.
- **Category drift tests:** `tvd_test` (permutation p-value), `drift_z_test`
  (`prop.test`), `chisq_drift` and `g_drift` (goodness of fit against the reference
  proportions, with expected counts and residuals).
- **Per-column and dataset decisions:** `column_drift`, evidently's per-column decision
  with all 18 tests (`ks`, `anderson`, `cramer_von_mises`, `es`, `mannw`, `t_test`, `ed`,
  `empirical_mmd`, `wasserstein`, `psi`, `kl_div`, `jensenshannon`, `hellinger`,
  `chisquare`, `g_test`, `z`, `fisher_exact`, `TVD`), its default thresholds and its
  automatic test choice; `dataset_drift` (share of drifted columns) and the Python helper
  `drift_report`, which compares two frames column by column.
- `energy_distance_1d` (scipy's energy distance) and `empirical_mmd_bandwidth`.
- **Input layout:** every function takes two null-padded columns or one long-form column
  with an `is_reference=` mask, so `group_by(feature)` after an unpivot checks all
  features at once.
- Validated against the upstream `drift_reference.csv` fixture (philentropy, transport,
  `prop.test`, `chisq.test`, scipy).

#### Monitoring

New pages: [Model Monitoring](docs/api/tests/monitoring.md) and
[Monitoring Classes](docs/api/classes/monitoring.md).

- **Fitted-reference classes**, each with `to_dict` / `from_dict` persistence:
  - `IsotonicCalibrator` and `PlattCalibrator` (scikit-learn's isotonic and sigmoid
    calibration).
  - `PCA` (R `prcomp`, optionally scaled): `transform`, `reconstruct`,
    `reconstruction_error`, `n_components_for_variance`.
  - `ReconstructionDrift` (NannyML's `DataReconstructionDriftCalculator`): `row_errors`,
    `chunk_error`, `thresholds`.
  - `CBPE` (NannyML's confidence-based performance estimation): `estimate`, `realized`.
- **Expressions that take a fitted model** through `model=` (the object or its
  `to_dict()`), so `group_by(chunk)` scores every chunk against one reference:
  `calibrate`, `pca_transform`, `pca_reconstruct`, `pca_reconstruction_error`,
  `reconstruction_error`, `reconstruction_row_errors` and `cbpe_estimate`; matrices as a
  list of columns or one `List` / `Array` column.
- **Thresholds:** `threshold_band` (NannyML's standard-deviation, constant and relative
  thresholds with value limits), `threshold_alert` and `realized_performance`.
- **Embedding drift:** `embedding_distance_drift` (euclidean, cosine, cityblock,
  chebyshev), `embedding_ratio_drift`, `embedding_mmd_drift` (fixed or bootstrap
  thresholds) and `embedding_mmd_bandwidth`.
- Validated against the upstream fixtures `monitoring_nannyml_reference.csv`
  (NannyML 0.13.1, scikit-learn), `monitoring_r_reference.csv`, `pca_mmd_reference.csv`
  (R `prcomp`) and the embedding case of `drift_reference.csv`.

#### Splines and transformations (rms)

New pages: [Regression Splines & Terms](docs/api/regression/splines.md) and
[Response Transformations](docs/api/regression/transform.md).

- **Restricted cubic splines** as `rms::rcs` / `Hmisc::rcspline.eval`:
  - `ps.rcs` returns a struct of `x, x', x'', ...`. Knots default to the RMS Table 2.3
    quantiles (placed per group) or come from `knots=`; `norm` is 0/1/2.
  - `ps.rcs_knots` gives the knots `rcspline.eval(knots.only=TRUE)` places, and
    `ps.rcs_restate` matches `rcspline.restate`.
  - Validated against the upstream `Hmisc` / `rms` fixtures.
- **Linear and B-spline bases:** `ps.lsp` (`rms::lsp`), and `ps.bspline` /
  `ps.bspline_knots` (scikit-learn `SplineTransformer`: uniform / quantile / explicit knots,
  five extrapolation modes, `include_bias`). Validated against `rms` and scikit-learn.
- **Spline formula terms** in every `*_formula` builder: `rcs(x, 4)`, `rcs(x, c(...))`,
  `lsp(x, c(...))` and `bs(x, n_knots, degree, ...)`. Knots are placed per group inside
  `group_by` / `over`.
- **`ps.Terms` / `ps.terms(formula)` term structure:** maps term names to design-column
  positions, with nonlinear sub-columns, interaction parents, the design expressions,
  `anova_kwargs()` for per-term `ps.anova_table`, and a plain-data `to_dicts()` format for
  the coming Wald chunk tests, effects, nomograms and `pentrace`.
- **Box–Cox:** `ps.box_cox` (profile likelihood of `λ` with its likelihood-ratio interval,
  `MASS::boxcox`), `ps.box_cox_transform` and `ps.box_cox_inverse`.
- **Smearing:** Duan's back-transformation `ps.smearing_estimate` (`Hmisc::smearingEst`;
  mean, median, quantile or naive, for log / Box–Cox / sqrt / identity models).
- **`Hmisc::areg`** additive regression with optimal transformations of both sides: the
  `ps.areg` expression and the `Areg` class (transformed values, `predict`, `transform_y`,
  `inverse_y`, `x_bases`, bootstrap optimism).
- Box–Cox, smearing and areg are validated against the upstream `MASS` / `Hmisc` fixtures.

#### Models

- **Ordinal (cumulative link) models**, as `rms::orm` / `lrm` / `MASS::polr`: the
  `Ordinal` class and the `ordinal`, `ordinal_summary`, `ordinal_predict` (mean, linear
  predictor, quantile with limits), `ordinal_predict_proba` and `ordinal_po_test`
  expressions.
  - Five links (logistic, probit, loglog, cloglog, cauchit), continuous outcomes
    (`orm`), weights, offsets and a ridge penalty.
  - Intercepts in `orm`'s sign convention, plus `polr` `thresholds`.
  - `rms::robcov` cluster-robust standard errors (`cluster=` / `cluster_vcov`).
  - `Mean.orm` / `Quantile.orm` with limits, category and exceedance probabilities, the
    proportional-odds score test and `Ordinal.xmean_ordinaly`.
  - Validated against the upstream `rms` / `MASS` fixtures.
- **Continuation-ratio ordinal model** (`rms::cr.setup` + `lrm`): the
  `ContinuationRatio` class (cohort-specific slopes, weights, conditional and category
  probabilities, `cr_setup`) and the `continuation_ratio`, `continuation_ratio_summary`
  and `continuation_ratio_predict` expressions.
- **Multinomial logistic regression** with sklearn's elastic-net objective: the
  `MultinomialLogistic` class and the `multinomial_logistic` /
  `multinomial_logistic_predict` expressions (coefficient matrix as
  `List[List[Float64]]`, class probabilities). The unpenalized fit (`C=inf`) is
  validated against `nnet::multinom`.
- **Outcome coding of the ordinal / multi-class models:** in the expressions, String
  outcomes are coded in sorted order and `pl.Enum` outcomes in category order; the
  classes take string labels with an optional `levels=` order.
- **Generalized least squares** for longitudinal data, as `nlme::gls`: the `GLS` class
  and the `gls`, `gls_summary` and `gls_predict` expressions.
  - Correlation: independent, compound symmetry, AR(1), continuous AR(1), exponential /
    Gaussian / linear / spherical (with nugget) and unstructured.
  - Variance functions varIdent / varPower / varExp; REML or ML.
  - `intervals` of the variance–covariance parameters, response / Pearson / normalized
    residuals, `predict` with standard errors and the semivariogram.
- **Causal mediation analysis**, as `mediation::mediate` (linear models): the
  `Mediation` class and the `mediate` / `mediate_summary` expressions — ACME, ADE, total
  effect and proportion mediated with bootstrap (percentile / BCa), Sobel or
  quasi-Bayesian inference.

### Changed

- **Additive release:** no existing function, class, default or output field changed;
  everything above is new API.

## [0.11.0] - 2026-12-14

### Added

#### Statistics

- **t-tests and robust location tests:**
  - `ttest_ind` and `ttest_paired` return `df`, `mean_x`, `mean_y`, `ci_lower` and
    `ci_upper` after `statistic` / `p_value`, as the `TTestInd` / `TTestPaired` classes
    (paired: `mean_x` is the mean difference, `mean_y` is NaN). Validated against R
    `t.test`.
  - `yuen_test` returns `df`, `diff`, `trimmed_mean_x`, `trimmed_mean_y`, `ci_lower` and
    `ci_upper`, as the `YuenTest` class. Validated against `WRS2::yuen`.
  - The `brunner_munzel` expression returns `df`, `estimate` (P(X < Y) + 0.5 P(X = Y)),
    `ci_lower` and `ci_upper` (NaN unless `alpha` is given), as the `BrunnerMunzel`
    class. Validated against `lawstat::brunner.munzel.test`.
  - `kruskal_wallis` and the `KruskalWallis` class return `df` (k - 1), as R
    `kruskal.test`.
- **ANOVA and variance tests:**
  - `brown_forsythe` and the `BrownForsythe` class return the F degrees of freedom `df1`
    and `df2` (R `car::leveneTest(center = median)`).
  - `one_way_anova` returns `group_sizes` (List(UInt32)), `group_means` (List(Float64)),
    `grand_mean` and `ss_total` (the last two NaN for `kind="welch"`).
  - `two_way_anova` returns `levels_a`, `levels_b`, the total row (`total_ss`,
    `total_df`, `total_ms`), `cell_means` (List(List(Float64)), rows = levels of A,
    columns = levels of B, sorted-label order) and `marginal_means_a` /
    `marginal_means_b`.
  - `repeated_measures_anova` returns the subjects row (`subjects_ss`, `subjects_df`,
    `subjects_ms`), Mauchly's `mauchly_chi_square` / `mauchly_df`, the corrected degrees
    of freedom (`gg_df_num`, `gg_df_den`, `hf_df_num`, `hf_df_den`) and
    `condition_means` / `subject_means` (List(Float64), sorted-label order). Validated
    against `aov(Error())`, `mauchly.test` and `car::Anova`.
- **Normality and dependence:**
  - `dagostino` and the `DAgostino` class return the component z-scores `z_skewness`
    and `z_kurtosis`. Validated against `moments::agostino.test` /
    `moments::anscombe.test`.
  - `distance_cor` returns `dcov`, `dvar_x` and `dvar_y` (V-statistics, as R
    `energy::dcov`).
- **Equivalence tests:** all ten `tost_*` expressions return the two one-sided tests
  (`lower_statistic`, `lower_p_value`, `upper_statistic`, `upper_p_value`) and `df`
  (NaN for the proportion, Wilcoxon and bootstrap TOSTs). Validated against `t.test` /
  `wilcox.test` with shifted `mu` and the Fisher-z / Wald-z formulas.
- **Forecast comparison and bootstrap:**
  - `clark_west` returns `p_value_two_sided` (`2 * P(Z > |statistic|)`) after the
    one-sided `p_value`. Validated against the upstream R reference.
  - `model_confidence_set` returns `eliminated_models` (List(UInt32), the removed
    models in elimination order) and `step_p_values` (List(Float64), the raw p-value of
    each tested elimination step, aligned with `elimination_order`; the MCS p-values are
    their running maximum). Validated against R `MCS::MCSprocedure`.
  - `StationaryBootstrap`, `CircularBlockBootstrap` and `MovingBlockBootstrap` have
    `sample_indices(n, length=None)`, returning the resampled positions as an int64
    array (same random stream as `sample`, so each call advances it). Validated against
    exact block-bootstrap variances and `boot::tsboot`.
- **Categorical tests:**
  - `chisq_test` returns the `expected` counts and the Pearson `residuals`
    (`(o - e) / sqrt(e)`, never continuity corrected) as `List(List(Float64))`
    matrices, one inner list per table row; `g_test` returns `expected`;
    `chisq_goodness_of_fit` returns `expected` and `residuals` per category
    (`List(Float64)`). Validated against R `chisq.test()$expected` / `$residuals`.
  - `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef` return `se`,
    `ci_lower` and `ci_upper` after `p_value`. Only `cohen_kappa` fills them (upstream
    SE and 95% Wald interval); the other three have no upstream SE or CI, so they are
    NaN. See "Behaviour changes" for `statistic`.
- **Distribution distances:**
  - `mmd_test(kernel=)` selects the kernel: `"gaussian"` (default, unchanged),
    `"laplacian"` (`exp(-|a - b| / bandwidth)`), `"linear"` or `"polynomial"`
    (`(scale * a * b + offset)^degree`, options `degree=2`, `scale=1.0`, `offset=1.0`).
    `bandwidth` is NaN for the linear and polynomial kernels.
  - New `mmd_test_nd(x_cols, y_cols, ...)`, the multivariate MMD test with the same
    kernel options and the n-d median-heuristic bandwidth (median euclidean distance of
    the pooled rows), mirroring `energy_distance_nd`. Validated against the upstream R
    reference and the unbiased MMD² computed in R for every kernel.
  - New `wasserstein_distance(x, y, p=1)` (p-Wasserstein distance, R
    `transport::wasserstein1d`) and `wasserstein_test(x, y, p=1, n_permutations, seed)`
    returning `distance`, `distance_normed` (distance over the population SD of `x`,
    evidently's drift score) and a permutation `p_value`. Validated against the upstream
    R reference (`transport`, `twosamples::wass_test`).

#### Survival

- **Kaplan–Meier and log-rank:**
  - New `kaplan_meier(time, event, conf_type="log", conf_level=0.95)`, the Kaplan–Meier
    curve with Greenwood standard errors (R `survival::survfit`). Returns a struct of
    parallel list fields, one entry per distinct time (`time`, `n_risk`, `n_event`,
    `n_censor`, `survival`, `std_err`, `ci_lower`, `ci_upper`), then the scalar `n` and
    the per-time list `std_err_log`; `conf_type` is `"log"`, `"log-log"` or `"plain"`. `event` is boolean
    or 1/0. Works in `select`, `group_by().agg()` and `over`.
  - New `log_rank(time, event, group)`, the k-group log-rank test (R
    `survival::survdiff`): `statistic` (chi-squared), `df`, `p_value` and the per-group
    lists `groups` (labels cast to String, sorted), `n`, `observed` and `expected`.
  - Both are validated against the upstream R reference and local `survfit` /
    `survdiff` references (conf levels 0.99 / 0.8, string groups, ties, a group with
    zero expected events).
- **Cox proportional hazards:**
  - `CoxPH` class — Cox proportional hazards regression as R's `survival::coxph`
    (Efron/Breslow ties, case weights, offsets, strata, counting-process
    `(entry, time]` data, ridge penalty), with hazard ratios, LR/Wald/score tests,
    Harrell's C, `rms::cph` Dxy and R², `predict_survival` (`survfit.coxph` curves with
    confidence limits), `residuals(type=)` (martingale, deviance, score, Schoenfeld,
    scaled Schoenfeld, dfbeta, dfbetas), `robust_vcov(clusters)` and
    `cox_zph(transform=, terms=)`.
  - `ps.coxph`, `ps.coxph_summary`, `ps.coxph_predict` (`type="lp"`, `"risk"` or
    `"survival"` at `t`, with limits) and `ps.cox_zph` expressions, with `entry=`,
    `weights=`, `offset=`, `strata=` and (fit/summary) `cluster=` columns; they work
    with `group_by` / `.over()`.
- **Accelerated failure time:**
  - `AFT.survival_curve(x, times)` and `AFT.quantiles(x, probs)` (vector curves per
    row), `standardized_residuals`, `cox_snell_residuals`, `score_contributions` and
    `cluster_vcov(x, time, event, clusters)` (one- or multi-way;
    `survreg(..., cluster = id)`).
  - `AFT.lr_test(reduced)` and `AFT.model_lr_test()`.
  - `ps.aft_predict_survival_curve(times=)` and `ps.aft_predict_quantiles(probs=)`
    list-valued expressions, and a `cluster=` argument on `ps.aft_summary` for
    cluster-robust standard errors.
- **Validation:** Cox PH and AFT are validated against R (`survival::coxph`,
  `residuals.coxph`, `cox.zph`, `survfit.coxph`, `rms::cph`, `survreg`) on the upstream
  `anofox-regression` 0.12.2 fixtures, vendored byte-identically and sha256-pinned.

#### Regression

- **GLM classes** (`Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`,
  `Gamma`, `Tweedie`; "the classic GLM classes" below):
  - `vcov()` (R `vcov(glm)`) on the classic GLM classes and `LogisticRegression`.
  - `offset=` in `fit` and in `predict` / `predict_proba` / `predict_linear` /
    `predict_eta`; binomial prior `weights=` on `Logistic`, `Probit` and `Cloglog`
    (R `glm(cbind(s, f) ~ x)`); `error_on_non_convergence=` on all seven; `family`,
    `prior_weights`, `converged`, `pearson_residuals`, `deviance_residuals` and
    `working_residuals` getters where missing.
  - `Poisson(link="identity" | "sqrt")`, `Gamma(link_power=)`,
    `NegativeBinomial(theta_max_iter=, theta_tolerance=)` plus `predict_linear` and
    `overdispersion_ratio`, `predict_linear` on `Probit` / `Cloglog`, `predict_eta` on
    `Tweedie`.
  - `cluster_vcov(x, y, clusters, cluster_type="hc0", cadjust=True)` on the classic GLM
    classes and `PenalizedGLM`, one- or multi-way (R `sandwich::vcovCL`).
  - `lr_test(reduced)`, `model_lr_test()`, `profile_confint(x, y, level=, offset=)`,
    `score_test(x, y, x_add, offset=)` and `wald_test(contrast, rhs=, vcov=)`.
- **GLM expressions:**
  - `ps.gamma`, `ps.gamma_summary` and `ps.gamma_predict` (mirroring `ps.poisson*`);
    `link_power=` on `ps.tweedie`, `tweedie_summary` and `tweedie_predict`; `se=` on
    `ps.negative_binomial_predict`; `compute_inference=` / `confidence_level=` on
    `ps.logistic_regression` (trailing Wald inference fields); `interval="confidence"`,
    `level=` and `vcov_type=` on `ps.penalized_glm_predict`.
  - `ps.lr_test`, `ps.glm_score_test` and `ps.profile_confint` (R
    `anova(test = "LRT" / "Rao")`, `statmod::glm.scoretest`, `confint(glm)`) and the
    `ps.wald_test(beta, vcov, contrast, rhs=, df_residual=)` function
    (`car::linearHypothesis`).
- **GLMM and penalized GLM:**
  - `GLMM` `n_agq=` (lme4 `nAGQ`: joint Laplace and adaptive Gauss–Hermite quadrature),
    `aic`, `bic`, `n_parameters`, `n_observations`, `df_residual`, `sd_random`,
    `var_random`, `fitted_values`, `fitted_population`, `residuals`,
    `pearson_residuals`, `random_effects_conf_int`, `factor_random_effects_conf_int`
    and `factor_random_effects_se_matrix`.
  - `PenalizedGLM.augment`, `PenalizedGLM.predict_se` (with offset) and
    `PenalizedGLM.partial_residuals` (R `residuals(glm, type = "partial")`).
- **Linear and shrinkage models:**
  - `WLS` fit statistics (`adj_r_squared`, `mse`, `rmse`, `f_statistic`, `f_pvalue`,
    `aic`, `bic`, `log_likelihood`, `residuals`, `fitted_values`, `n_observations`,
    `n_parameters`), `weights` and `solve_method=`; `OLS(rank_tolerance=)`.
  - `Ridge.vcov()`, `Ridge.select_lambda(X)`, `Ridge.gram_condition_number(X)`,
    `Ridge(solve_method=)`; `lambda_scaling="glmnet"` on `Ridge`, `ElasticNet` and the
    `ridge*` / `elastic_net*` / `lasso*` expressions, which also take `max_iter=` /
    `tol=`; `ElasticNet.n_nonzero`.
  - `LARS.coefs_path` / `active`; `BayesianRidge.sigma` / `log_marginal_likelihood`;
    `ARD.kept_features` / `sigma` / `sigma_diag`; per-coefficient
    `BLS(lower_bounds=, upper_bounds=)`; `Huber.weights` (IRLS weights);
    `Quantile(epsilon=)`; `Isotonic(tolerance=)` and `fit(..., weights=)`;
    `PSpline.knots` / `covariance` / `predict_interval` / `PSpline.from_parts`;
    `PLS.weights` / `x_loadings` / `y_loadings` / `scores` / `x_means` / `y_mean`.
  - `converged` / `iterations` on `Huber`, `Quantile`, `BayesianRidge`, `ARD`, `ALM`
    and `TheilSen`.
- **Dynamic, ALM and online models:** `LmDynamic(auto_span=True)` (greybox
  `lmDynamic(f = NULL)`) with `span`, `span_criterion(f)`, `model_specs`,
  `distribution` and `predict_interval`; `Aid(anomaly_alpha=)`; `RLS.update(x, y)`
  (online learning) and `RLS.p_matrix`; `ALM.vcov()`, `t_statistics`, confidence
  intervals, intercept inference, `loss` and `extra_parameter`; `interval=` / `level=`
  on `ps.lm_dynamic_predict`.
- **Quantile regression inference** (quantreg `summary.rq` / `predict.rq`):
  `Quantile.inference(X, y, se="nid" | "iid" | "boot", level=)`,
  `Quantile.predict_interval`, `Quantile.process(X, y, taus)` (regression-quantile
  process) and `Quantile.hall_sheather_bandwidth(tau, n)`; `alpha=`, `se=`, `n_boot=`
  and `seed=` on `ps.quantile_summary` (default output unchanged); `alpha=`,
  `interval="confidence"`, `level=` and `se=` on `ps.quantile_predict`; the new
  `ps.quantile_process` expression.
- **Missing values:** `na_action=` (`"omit"` default, `"exclude"`, `"fail"`, `"pass"`;
  R `na.action`) on `OLS`, `WLS`, `Ridge`, `ElasticNet` and the classic GLM classes,
  with `na_action` / `n_na_removed` getters; `"exclude"` pads residuals and fitted
  values with NaN as `na.exclude`. `residuals` and `fitted_values` getters on `Ridge`,
  `ElasticNet` and the classic GLM classes.
- **Diagnostics:** `ps.variance_decomposition` (Belsley–Kuh–Welsch proportions, R
  `olsrr::ols_eigen_cindex`); trailing `df` / `adjusted_gvif` fields on
  `ps.generalized_vif` (R `car::vif`); `ps.nested_f_test(reduced=[indices], full=...)`;
  `ps.anova_table(rank_tolerance=)`; `ps.breusch_pagan(z=...)` (custom auxiliary
  regressors, `bptest(varformula = ~ z)`).
- **Rust API (rlib):** additive `ridge_fit_with`, `elastic_net_fit_with`,
  `ridge_summary_fit_with`, `elastic_net_summary_fit_with`, `ridge_predict_fit_with`,
  `elastic_net_predict_fit_with`, `quantile_summary_fit_with`,
  `quantile_predict_fit_with`, `lm_dynamic_predict_fit_with`,
  `penalized_glm_predict_fit_with`, `anova_table_fit_with`, `nested_f_test_indices_fit`,
  `breusch_pagan_z_fit`, `variance_decomposition_fit`, `quantile_summary_fit_se`,
  `quantile_process_fit`, `glm_lr_test_fit`, `glm_score_test_fit` and
  `glm_profile_confint_fit`, with new kwargs structs. `PenalizedGlmKwargs` keeps its
  0.10 field set (the predict-only `interval` lives in `PenalizedGlmPredictKwargs`).

### Changed

- **Output schemas are additive:** every new output field is appended after the
  existing ones; no existing field was renamed or reordered.
- **`distance_cor` docs** now state that `ci_lower` / `ci_upper` are always NaN and that
  `n_permutations=0` gives a placeholder `p_value` of 1.0, not a test result.

### Behaviour changes

- **Categorical association measures — `statistic` is now the z statistic:** in
  `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef` the `statistic`
  field used to hold the standard error. It now holds the z statistic of the test
  (`kappa / se` for `cohen_kappa`; NaN for the other three, which have no upstream test
  statistic), and the SE moved to the new `se` field. Code that read the SE from
  `statistic` must read `se`. For `cramers_v`, `phi_coefficient` and `contingency_coef`
  the value was always NaN, so only the meaning changes.
- **Known discrepancy — Cohen's kappa SE vs R:** the kappa SE is upstream's
  approximation and differs from `psych::cohen.kappa`'s Fleiss–Cohen–Everitt SE, so
  kappa's `statistic`, `p_value` and interval are approximate.

## [0.10.1] - 2026-12-14

### Fixed

- `summary()`, `to_dict()` and `__repr__` of every model and test class now list
  their fields in a fixed, process-independent order (headline statistics and the
  coefficient table first, other fields alphabetically, bulky per-observation arrays
  and `model_info` last). Previously the order changed between Python processes.
- `PSpline.fit`, `.predict` and `.score` accept a 1-D `x` of shape `(n_samples,)`
  (treated as the single predictor column). Input that is neither a 1-D nor a 2-D
  float64 array now raises a `TypeError` naming the accepted shapes instead of
  `'ndarray' object is not an instance of 'ndarray'`.
- `StationaryBootstrap`, `CircularBlockBootstrap` and `MovingBlockBootstrap` expose
  their parameters as properties (`expected_block_length` / `block_length`, `seed`);
  `to_dict()` returns them instead of `{}`, and `__repr__` / `summary()` show them.
- The signatures of `LmDynamic` (`lowess_span=0.3, max_models=4096`) and
  `LogisticRegression` (`penalty="l2"`) show their real defaults instead of `...`
  in `help()`, `inspect.signature` and the type stubs. `None` is still accepted for
  `lowess_span` / `max_models`.
- Documentation images rendered from pre-0.10 outputs were regenerated.

## [0.10.0] - 2026-12-14

Engine and stack upgrade: `anofox-statistics` 0.4.7 → 0.10.1 and `anofox-regression`
0.5.22 → 0.12.2, built against polars 0.55 / pyo3 0.29. The release exposes the new
statistics and regression surface of both crates and adopts their R-matching fixes,
which change some outputs; see "Behaviour changes" before upgrading.

### Added

#### Statistics surface (anofox-statistics 0.10.1)

Each function is R-validated against the upstream reference fixtures of
anofox-statistics `v0.10.1` (`tests/test_stats_surface_v010.py`).

- **`ps.ttest_1samp(x, mu, alternative, conf_level)`:** one-sample t-test returning
  `statistic`, `df`, `p_value`, `estimate`, `ci_lower`, `ci_upper` and `cohens_d`
  (R `t.test`).
- **Distribution tests:** `ps.ks_test_2sample` (R `ks.test`, exact and asymptotic),
  `ps.ad_test_ksamp` (k samples, R `kSamples::ad.test`), `ps.cvm_test_2sample`
  (exact and asymptotic Cramér-von Mises) and `ps.epps_singleton_test` (scipy
  `epps_singleton_2samp`).
- **Time-series diagnostics:** `ps.acf`, `ps.pacf` (R `acf` / `pacf`), `ps.ljung_box`,
  `ps.box_pierce` (R `Box.test` with `lag` and `fitdf`) and `ps.durbin_watson_test`
  (R `lmtest::dwtest`, exact p-value by Imhof's method).
- **Block bootstrap:** `ps.bootstrap_mean_ci(..., method=)` and
  `ps.bootstrap_ci(..., method=, block_length=)` offer IID, stationary,
  circular-block or moving-block resampling (R `boot::tsboot`). The defaults give
  identical results to earlier releases. New `MovingBlockBootstrap` class, a moving
  (non-circular) block bootstrap next to `StationaryBootstrap` and
  `CircularBlockBootstrap`.
- **`ps.model_confidence_set`:** new trailing fields `mcs_p_values` (per model) and
  `elimination_order`, and a `bootstrap_method` option (`"stationary"` default,
  `"moving_block"`, `"circular"`, `"iid"`); `"moving_block"` reproduces R
  `MCS::MCSprocedure(k = block_length)`.
- **`ps.spa_test` / `ps.mspe_adjusted`:** new trailing field `p_value_lower`
  (Hansen's SPA_l).
- **`ps.mmd_test(..., bandwidth=)`:** `"median"` (default, the median heuristic as
  before) or a fixed Gaussian bandwidth; new trailing output field `bandwidth`.
- **`ps.p_adjust(..., n=)`:** the total number of hypotheses, R `p.adjust(p, method, n)`.
- **`ps.pairwise_t_test(..., conf_level=)`:** the level of `ci_lower` / `ci_upper`
  (R `emmeans` / `t.test`).
- **Rust API (rlib):** matching `*_fit` functions (`ttest_1samp_fit`,
  `model_confidence_set_with_method_fit`, `ks_test_2sample_fit`, `ad_test_ksamp_fit`,
  `cvm_test_2sample_fit`, `epps_singleton_test_fit`, `acf_fit`, `pacf_fit`,
  `ljung_box_fit`, `box_pierce_fit`, `durbin_watson_test_fit`). The existing
  `p_adjust_fit`, `pairwise_t_test_fit`, `mmd_test_fit`, `bootstrap_mean_ci_fit` and
  `bootstrap_ci_fit` accept the new options as optional trailing inputs.

#### Regression surface (anofox-regression 0.12.2)

The inference, diagnostics and model-option surface of anofox-regression 0.12. Every
addition is validated against R / scikit-learn references (anofox-regression `v0.12.2`
fixtures vendored byte-identically under `tests/fixtures/anofox_regression_v0_12_2/`,
plus `tests/fixtures/regression_surface_reference.{R,csv}`); tests in
`tests/test_regression_surface_{inference,diagnostics,kwargs}.py`.

- **Prediction standard errors:** `predict_se(x, level=0.95, interval="confidence",
  scale="response")` on `OLS`, `WLS`, `Ridge`, `Logistic`, `Probit`, `Cloglog`,
  `Poisson`, `NegativeBinomial`, `Tweedie` and `Gamma` → dict `fit`, `se_fit`, `lower`,
  `upper`, `df`, `residual_scale`, plus the `level`, `interval` and `scale` used
  (R `predict.lm` / `predict.glm(se.fit = TRUE)`). The
  `ols_predict`, `wls_predict`, `logistic_predict`, `poisson_predict`, `tweedie_predict`,
  `probit_predict` and `cloglog_predict` expressions take `se=True` for a trailing
  `{name}_se` field (default output unchanged).
- **Robust covariance:** `OLS` / `WLS` gain `vcov()`, `hc_vcov(x, hc_type)`
  (`sandwich::vcovHC`) and `cluster_vcov(x, clusters, cluster_type="hc1", cadjust=True)`
  (`sandwich::vcovCL`; one- or multi-way clustering).
- **Model comparison:** `ps.nested_f_test(y, reduced=[...], full=[...])` (R
  `anova(lm, lm)`) and `ps.anova_table(y, *x, anova_type="I"|"II", terms=None)` (R
  `anova(lm)` / `car::Anova(type = 2)`).
- **Heteroskedasticity tests:** `ps.breusch_pagan(y, *x, studentize=True)` and
  `ps.white_test(y, *x)` → `{statistic, df, p_value}` (`lmtest::bptest`).
- **Diagnostics:** `OLS` / `WLS` `partial_residuals(x, y)` (R
  `residuals(type = "partial")`), `added_variable(x, y)` (`car::avPlots`) and
  `press(x, y)`; `Ridge.loo(x, y)` (exact ridge LOO / PRESS);
  `ps.detect_separation(y, *x)` (exact LP separation check, `detectseparation`).
- **`augment` leave-one-out fields:** `ps.augment` and every PyModel `.augment()` append
  `loo_residual`, `loo_fitted` (exact, OLS/WLS) and `approx_loo_fitted`,
  `approx_loo_residual` (one-step, GLMs) after the existing seven fields.
- **Model options:**
  - `weights=` in `Poisson.fit` / `Gamma.fit` / `Tweedie.fit` (R `glm(weights = )`)
    and `Quantile.fit`.
  - `Poisson(estimate_dispersion=True)` (quasi-Poisson) with a `dispersion` getter.
  - `Quantile(alpha=...)` and `ps.quantile(..., alpha=...)` (L1, sklearn
    `QuantileRegressor`).
  - `Huber(scale="joint")` and `ps.huber(..., scale="joint")` (sklearn
    `HuberRegressor`).
  - `Ridge(conditioning_aware=(lambda_small, cond_threshold))` with an
    `effective_lambda` getter.
  - `TheilSen(compute_inference=True, ci_method="auto"|"exact"|"bootstrap")`
    confidence intervals (Sen 1968 / `trend::sens.slope`, or pairs bootstrap).
- **GLMM:** `GLMM.gaussian(satterthwaite=True)`, `satterthwaite_df`, `vcov`,
  `inference(ddf="wald"|"satterthwaite", level)`, `random_effects_se`,
  `random_effects_se_matrix` (lmerTest / lme4).
- **Bayesian:** `BayesianRidge` / `ARD` `credible_intervals(level)` and
  `predict_std(x)` (scikit-learn).
- **PSpline:** `lambda_` getter (the GCV-selected smoothing parameter, mgcv `sp`).
- **Rust API (rlib):** `breusch_pagan_fit`, `white_test_fit`, `detect_separation_fit`,
  `nested_f_test_fit`, `anova_table_fit`, `ols_predict_fit_se` / `wls_predict_fit_se` /
  `{logistic,poisson,tweedie,probit,cloglog}_predict_fit_se`, `quantile_fit_with`,
  `huber_fit_with` and their kwargs structs. Existing `*_fit` signatures are unchanged.

### Changed

- **Engines:**
  - `anofox-statistics` upgraded 0.4.7 → 0.10.1. No API changes in
    polars-statistics; the outputs listed under "Behaviour changes" now match R more
    closely.
  - `anofox-regression` upgraded 0.5.22 → 0.12.2. No Python API changes except the
    defaults below. The upstream fixes listed under "Behaviour changes" now reach
    every affected model. The upstream 0.9 API changes (`*Regressor` renames,
    `IterativeFit`, `#[non_exhaustive]` types, structured errors) are internal to the
    wrapper.
- **Polars / PyO3 stack:** built against polars 0.55, pyo3-polars 0.28, pyo3 0.29 and
  numpy 0.29 (was 0.52 / 0.25 / 0.26 / 0.26). pyo3 0.30 is not possible yet because
  pyo3-polars 0.28 pins 0.29. No API change. Rust users of the rlib need `polars` 0.55.
- **Supported Python polars:** `polars>=1.10,<3` (was `>=1.0.0`, which was never
  tested). The full suite passes on every release tested from 1.10.0 to 2.2.0, and CI
  now also runs it on the minimum version. Older 1.x releases lack
  `Expr.struct.unnest()`, which the docs use.
- **Rust:** declares `rust-version = "1.87"` (required by anofox-regression 0.12). The
  unused `rand`, `rand_chacha`, `polars-arrow` and `thiserror` dependencies are removed.
  faer stays at 0.23 and statrs at 0.18, because the anofox crates still require them.
- **Defaults:**
  - `NegativeBinomial`, `Probit`, `Cloglog` and `Tweedie` (and its variants) now
    default to `tol=1e-8`, R's `glm.control` epsilon and the upstream default. It
    was 1e-6, so a PyModel and its expression now converge to the same point.
  - `LmDynamic` / `ps.lm_dynamic` default to `max_models=4096`, the upstream
    default. It was 64, which made fits with 7 or more predictors fail, since every
    predictor subset is a candidate.
- **Rust API (rlib):** removed `expressions::penalized_glm_covariance_scale`.
  Upstream `vcov` already includes the dispersion, so the helper would apply it twice
  (see `PenalizedGLM` under "Behaviour changes").

### Behaviour changes

Outputs that differ from 0.9.0 for the same input. Every changed statistics output is
locked by an R-reference test (`tests/test_upstream_statistics_v010_parity.py`,
`tests/test_posthoc.py`) using the upstream R fixtures from anofox-statistics
`v0.10.1`; each regression fix is validated against R or scikit-learn upstream.

#### Hypothesis tests, ANOVA and post-hoc (anofox-statistics 0.4.7 → 0.10.1)

- **`ps.spa_test` / `ps.mspe_adjusted` (bug fix):** `p_value_consistent` and
  `p_value_upper` were **swapped** in earlier releases and are now correct
  (`p_value_consistent <= p_value_upper`). They are Hansen's bootstrap p-values,
  matching base-R Hansen (2005) within Monte-Carlo error. `statistic` is Hansen's
  (2005) studentized statistic, about √n smaller than before. `n_bootstrap = 0`,
  fewer than 2 observations or a non-positive `block_length` now give NaN.
- **`ps.model_confidence_set`:** follows Hansen, Lunde & Nason (2011) as
  `MCS::MCSprocedure`. One set of bootstrap indices is shared across elimination
  steps, MCS p-values are running maxima, the `(c + 1) / (B + 1)` correction is
  gone, and the result no longer depends on hash-map order. `mcs_p_value` and
  `included_models` can differ from earlier releases.
- **`ps.pairwise_t_test`:** `ci_lower` / `ci_upper` are now real intervals for
  `group2 - group1` instead of NaN. Pooled tests use R `emmeans` and Welch tests use
  `t.test`. The intervals are per-comparison for `p_adjust="none"` and
  Bonferroni-adjusted otherwise. One-sided alternatives give an infinite bound.
- **`ps.repeated_measures_anova`:** `hf_epsilon` is Lecoutre's corrected
  Huynh–Feldt estimate, capped at 1 and no longer floored at `gg_epsilon`, as
  `afex` / `car`. `hf_p_value` changes with it. `mauchly_p_value` gains the
  second-order term of `stats::mauchly.test`, which only affects 4 or more
  conditions.
- **`ps.icc`, ICC(2,1) and ICC(2,k):** `ci_lower` / `ci_upper` use the
  Shrout–Fleiss / McGraw–Wong interval with Satterthwaite df, as `psych::ICC`. The
  other four types are unchanged.
- **`TTestInd` / `TTestPaired`:** for `alternative="less"` / `"greater"`,
  `conf_int` is the one-sided interval with an infinite bound, as `t.test`.
  Previously it was the two-sided interval.
- **`ps.semi_partial_cor` with two or more covariates:** `y` is residualized on all
  covariates jointly, as `ppcor::spcor.test`. Previously it used one covariate at a
  time. Results with a single covariate are unchanged.
- **Exact one-sided rank tests:** `ps.wilcoxon_signed_rank` / `ps.mann_whitney_u`
  with `exact=True` and `alternative="greater"` no longer round small upper tails to
  exactly 0 from about n = 60. They now match `wilcox.test(exact = TRUE)`.

#### Regression (anofox-regression 0.5.22 → 0.12.2)

- **`ElasticNet` / `ps.elastic_net` (bug fix):** previously returned a
  soft-thresholded ridge fit. It now returns the elastic-net solution by coordinate
  descent, so the coefficients change for every fit with `alpha > 0` and
  `lambda > 0`.
- **`Poisson`:** standard errors use dispersion 1, as `glm(family = poisson)`.
  Previously overdispersed fits used quasi-Poisson SEs; the new
  `Poisson(estimate_dispersion=True)` gives quasi-Poisson SEs explicitly.
- **GLMs:**
  - IRLS converges to `1e-8`, R's default, so default fits change in the 5th–6th
    significant digit (see also the `tol` defaults under "Changed").
  - Collinear columns are aliased.
  - The null deviance honours offset, intercept and prior weights.
  - The binomial log-likelihood, AIC and BIC with trial weights include the
    binomial coefficient.
  - Weighted binomial residuals use the prior weights.
  - L2-penalised logistic SEs include the penalty.
- **`PenalizedGLM`:** `vcov` applied the dispersion φ twice for Gamma, Tweedie and
  quasi-Poisson; it now matches `vcov(glm)` and the reported standard errors.
  `model_info["model_type"]` is now `"glm"` instead of `"penalized_glm"`; family
  and link are unchanged.
- **`PSpline`** is `mgcv`'s `bs = "ps"` smooth, so fitted values change.
- **`BLS` / NNLS** are correct with non-zero bounds, unbounded coefficients or an
  intercept (BVLS).
- **PLS** `explained_variance_ratio` is no longer always `1/ncomp`.
- **Quantile regression** `pseudo_r_squared` uses the weights and the correct null
  model.
- **WLS** with zero weights uses the right residual df.
- **Diagnostics:** generalized VIF is the Fox–Monette GVIF, and the condition-number
  severity labels use the Belsley–Kuh–Welsch scale-free index.
- **`RANSAC`** tie-breaking and **`TheilSen`** subsampling follow scikit-learn.
- **Inference:** standard errors and intervals use a QR of the design, and p-values
  below ~1e-16 no longer underflow to 0.
- **`ALM`** follows `greybox::alm`. That covers standard errors for every
  distribution, AIC/AICc/BIC parameter counts, the MSE / MAE / HAM / ROLE losses,
  and Box–Cox, Beta and Student-t optima. `Aid` scores candidates by maximum
  likelihood.
- **`LmDynamic`:** real LOWESS smoothing, all predictors considered (previously only
  the first six), weights as `greybox::lmDynamic` (see also the `max_models` default
  under "Changed").
- **`BayesianRidge` / `ARD`** follow scikit-learn exactly. The `LARS` information
  criteria, the LassoLars drop rule (0.10) and the GLMM θ estimate are refined.

#### Missing and non-finite input

- **PyModels and NaN input:** a `fit` whose `X` or `y` contains NaN now drops those
  rows, as R's `na.omit`. Previously OLS / GLMs raised and Ridge returned NaN
  coefficients. `n_observations`, `residuals` and `fitted_values` cover the complete
  cases only, and `predict` returns NaN for rows with NaN. Infinite values still
  raise; they are rejected upstream. The Polars expressions are unchanged: they keep
  following `null_policy` and already drop non-finite rows.

## [0.9.0] - 2026-11-11

Bug-fix release: numeric inputs of any integer/float width now work in every
expression, and the Rust rlib no longer pulls in pyo3.

### Fixed

- Rust rlib builds no longer pull in pyo3. `pyo3-polars` is now optional and
  enabled only by the `python` feature, and every `#[polars_expr]` plugin
  shim and its shim-only output-dtype helpers compile only with that
  feature, so `default-features = false` consumers get no
  pyo3/pyo3-ffi/pyo3-polars. No public Rust API was removed. CI now runs
  `cargo clippy --no-default-features --lib -- -D warnings` and asserts
  pyo3 is absent from the no-default dependency tree. (#51)
- The Rust dependency instructions (README, docs, crate docs) now use a git
  dependency pinned to a release tag, since the crate is not on crates.io. (#51)
- Every expression and Rust `*_fit` function now upcasts Int8–Int64, UInt8–UInt64,
  Float32, Boolean and all-null inputs to Float64 wherever it reads floating-point
  data. `ps.spearman` on a `u32` column no longer fails with "expected `Float64`,
  got `u32`" (#52).
- Integer dtypes are strict-cast to UInt32 wherever counts or codes are read, so
  negative or out-of-range values raise instead of being nulled (#52).
- Integer covariates passed to `ps.partial_cor` / `ps.semi_partial_cor` were
  silently dropped and are now used (#52).
- Rust `*_fit` callers passing non-Float64 numeric X columns to OLS and the
  regression diagnostics no longer get NaN- or zero-filled design matrices, and
  null-dropping predict no longer panics on them (#52).
- Non-numeric columns still raise a dtype error. This now also applies to
  regression X columns and correlation covariates, which previously degraded
  silently (#52).

## [0.8.0] - 2026-10-16

polars-statistics now ships a Claude Code plugin with five Agent Skills,
bundled inside the wheel, so Claude can discover and apply the library's
API from accurate, version-pinned cheat-sheets.

Upstream crate refresh: `anofox-statistics` 0.4.2 → 0.4.7 and `anofox-regression`
0.5.13 → 0.5.22 — new API exposed and R-matching fixes adopted, plus two new
model families (penalized GLM, AFT survival regression). This release is an
exposure/correctness pass on the existing `anofox-*` surface — the
confidence-level/effect-size/bootstrap additions those crates now provide — and
also exposes the family-generic penalized GLM and accelerated-failure-time
survival engines `anofox-regression` added in 0.5.16.

### Added

- **Claude Code plugin & Agent Skills** — the repo-root
  `.claude-plugin/marketplace.json` plus the `plugins/polars-statistics/`
  plugin (`plugin.json`; five auto-surfaced skills: getting-started,
  hypothesis-tests, anova, regression, results; `ROUTING.md`). Every skill
  code example is executed against the live API. Install with:
  ```
  /plugin marketplace add DataZooDE/polars-statistics
  /plugin install polars-statistics@polars-statistics
  ```
- **Skills bundled in the wheel** — after `pip install polars-statistics`
  the plugin tree is present at `polars_statistics/_plugin/`
  (`marketplace.json`, `.claude-plugin/plugin.json`, `skills/*/SKILL.md`,
  `ROUTING.md`), found via
  `pathlib.Path(polars_statistics.__file__).parent / "_plugin"`.
- **Effect sizes** — `ps.cohens_d("x", "y", kind="student"|"welch"|"paired", mu)` and
  `ps.cohens_d_one_sample("x", mu)`, matching R `effectsize::cohens_d` exactly.
- **Rank-biserial correlation** — `ps.rank_biserial("x", "y", mu)`,
  `ps.matched_pairs_rank_biserial("x", "y", mu)`, and
  `ps.rank_biserial_from_u(u1, n1, n2)` (scalar literal args), cross-checked
  against `MannWhitneyU.statistic`.
- **Normality** — `ps.jarque_bera("x")` returns
  `struct{statistic, p_value, skewness, kurtosis, n}`, matching R
  `tseries::jarque.bera.test`.
- **Bootstrap confidence intervals** — `ps.bootstrap_mean_ci("x", n_bootstrap,
  conf_level, block_length, seed)` with IID, stationary, and circular-block
  resampling; `ps.bootstrap_ci("x", statistic="mean"|"median"|"std", n_bootstrap,
  conf_level, seed)` — a fixed-statistic dispatch to native Rust closures (no
  arbitrary Python callables; the upstream generic closure cannot cross the
  Python FFI boundary without a GIL-reentrancy hazard). `bootstrap_ci("mean", ...)`
  is bit-identical to `bootstrap_mean_ci(block_length=0, ...)` for the same seed.
- **`conf_level` kwarg** (default `0.95`, unchanged default behaviour) on
  `ps.binom_test`, `ps.prop_test_one`, `ps.prop_test_two`, and `ps.fisher_exact`.
- **`ps.fisher_exact_conditional(a, b, c, d, alternative, conf_level)`** — R
  `fisher.test`-semantics conditional-MLE odds ratio and exact conditional
  interval, distinct from `fisher_exact`'s sample odds ratio + Woolf interval.
- **Robust regression inference** — `Huber(compute_inference=False,
  confidence_level=0.95)` and `RANSAC(compute_inference=False,
  confidence_level=0.95)` PyModel kwargs, each with 9 Option-safe inference
  getters (`std_errors`, `t_statistics`, `p_values`, `conf_interval_lower`,
  `conf_interval_upper`, `intercept_std_error`, `intercept_t_statistic`,
  `intercept_p_value`, `intercept_conf_interval`); validated against
  `MASS::rlm(method="XtX")`.
- **`RANSAC` inlier-fit statistics** — 9 inlier-OLS fit-stat getters
  (`adj_r_squared`, `mse`, `rmse`, `f_statistic`, `f_pvalue`, `aic`, `bic`,
  `log_likelihood`) and `RANSAC.inlier_fit()`, which returns a real fitted `OLS`
  instance over the inlier rows.
- **`TheilSen(univariate_pairwise=True)`** — selects the classical
  median-of-pairwise-slopes estimator (Sen 1968); `False` restores sklearn's
  spatial-median-over-subsamples estimator.
- **`NegativeBinomial(estimate_dispersion=False)`** PyModel kwarg + `.dispersion`
  getter, plus the `estimate_dispersion` kwarg on `ps.negative_binomial` /
  `negative_binomial_summary` / `negative_binomial_predict` /
  `negative_binomial_formula`; validated against `MASS::glm.nb()` Pearson-dispersion
  standard errors.
- **`RLS(initial_p_diagonal=1e6)`** PyModel kwarg (sets `P0 = delta * I`) +
  `initial_p_diagonal_value()` getter, plus the `initial_p_diagonal` kwarg on
  `ps.rls` / `rls_summary` / `rls_predict` / `rls_formula`.
- **`GLMM.z_values`, `GLMM.p_values`, `GLMM.conf_int(level=0.95)`** — Wald
  inference getters/method, validated against `lme4` 2.0.1.
- **`variance_factor()` / `leverage_new(x_new)`** on `OLS`, `WLS`, and `Ridge` —
  shared variance-factor and leverage API (column-count mismatches raise
  `ValueError`, never a panic).
- **`Ridge.std_errors` / `t_statistics` / `p_values` / `intercept_std_error`** —
  sandwich standard errors for `lambda_ > 0` (t-statistics/p-values are `None`,
  since a t-test is not valid on shrunken coefficients), delegating fully to OLS
  inference at `lambda_ = 0`; R-reference validated.
- **Penalized GLM** — `PenalizedGLM` class (`family="poisson"|"binomial"|
  "logistic"|"negative_binomial"|"gamma"|"tweedie"` with links, per-coefficient
  Normal/Laplace priors as plain tuples or dicts, ridge `lambda_`,
  `vcov_type="laplace"|"sandwich"|"naive"`, offsets, `estimate_dispersion` for
  quasipoisson standard errors, inference including the intercept, scaled
  `vcov`, `information`, separation) and the expressions `ps.penalized_glm`,
  `ps.penalized_glm_summary` (tidy table with confidence intervals),
  `ps.penalized_glm_predict` (response/link scale), `ps.penalized_glm_formula`,
  `_formula_summary`, `_formula_predict`; validated against R `glm`,
  `MASS::glm.nb()`, `negative.binomial(theta)`, and `quasipoisson`.
- **AFT survival regression** — `AFT` class (`distribution="weibull"|
  "exponential"|"lognormal"|"loglogistic"`, right censoring via an event
  indicator, priors, `vcov_type`, inference, `predict_quantile`/`_median`/
  `_survival`/`_cdf`) and `ps.aft`, `ps.aft_summary`, `ps.aft_predict_quantile`/
  `_median`/`_survival`/`_cdf`, `ps.aft_formula`, `ps.aft_formula_summary`,
  `ps.aft_formula_predict_quantile`/`_median`/`_survival`/`_cdf`; validated
  against R `survival::survreg`.
- **Post-hoc tests & multiple comparisons** — `ps.tukey_hsd(values, groups,
  conf_level=0.95)`, `ps.pairwise_t_test(values, groups, pooled_sd=True,
  p_adjust_method="holm", alternative="two-sided")`, `ps.dunn_test(values,
  groups, p_adjust_method="holm")` — long-format `(values, groups)` expressions
  returning a `List[Struct{group1, group2, n1, n2, estimate, statistic, df,
  p_value, p_adj, ci_lower, ci_upper}]` of pairwise rows, matching R's
  `TukeyHSD`, `pairwise.t.test`, and `dunn.test`. `ps.p_adjust(p,
  method="holm"|"hochberg"|"hommel"|"bonferroni"|"BH"/"fdr"|"BY"|"none")`
  reproduces R `p.adjust` for all seven methods. `ps.ptukey(q, nmeans, df,
  nranges=1, lower_tail=True)` / `ps.qtukey(p, nmeans, df, nranges=1,
  lower_tail=True)` expose the studentized-range distribution CDF/quantile.
- **`ps.augment(y, *x, model=..., weights=None, residual_type=None, ...)`** —
  one combined, row-aligned per-observation diagnostics expression (`fitted`,
  `residual`, `std_residual`, `stud_residual`, `leverage`, `cooks_d`, `dffits`
  per input row) covering `ols`/`wls`/`logistic`/`probit`/`cloglog`/`poisson`/
  `negative_binomial`/`tweedie`/`gamma`, with `residual_type="response"|
  "pearson"|"deviance"` and an explicit Tweedie `link_power` kwarg; matches R
  `broom::augment` conventions. `.augment(x, y, residual_type=None)` is also
  available as a method on `OLS`, `WLS`, and all eight GLM PyModel classes
  (`Logistic`, `Probit`, `Cloglog`, `LogisticRegression`, `Poisson`,
  `NegativeBinomial`, `Tweedie`, `Gamma`).
- **`ps.eb_shrink(estimate, std_error, method="dl", tau_squared=None)`** —
  row-aligned empirical-Bayes (DerSimonian-Laird) shrinkage, returning
  `{shrunken, shrunken_se, weight, mu, mu_se, tau_squared, i_squared, q,
  n_groups}` per input row; matches R `metafor::rma(method = "DL")`/`blup()`.
- **GLMM families, offsets, per-factor random slopes** — `GLMM.negative_binomial
  (nb_theta=None)`, `GLMM.gamma()`, `GLMM.tweedie(power=1.5)` factories (log
  link); `offset=None` on `fit`/`fit_crossed`/`predict_fixed` (every family);
  `random_slopes_per_factor` on all six factories (crossed per-factor random
  slopes); `factor_random_cov(f)`/`factor_random_sd(f)`/
  `factor_random_effects_matrix(f)` per-factor accessors; `random_cov`/
  `random_effects_matrix`/`random_corr`/`n_random_effects`/`n_factors`/
  `is_reml`/`nb_theta` getters; validated against `lme4` 2.0.1.
- **`model_info`** — a `{model_type, family, link}` getter on all 30 fitted
  PyModel classes whose upstream type implements `HasModelInfo` (every linear,
  robust, sparse, smoother, GLM, GLMM, penalized-GLM, and AFT class).
- **GLM/OLS/WLS intercept inference and CI getters** — `intercept_std_error`,
  `intercept_t_statistic`/z, `intercept_p_value`, `intercept_conf_interval`,
  `t_statistics`, `conf_interval_lower`/`upper` (plus `std_errors`/`p_values`
  where missing) on `Logistic`, `Probit`, `Cloglog`, `LogisticRegression`,
  `Poisson`, `NegativeBinomial`, `Tweedie`, `Gamma`, `OLS`, and `WLS`; plus
  additive `compute_inference=True, confidence_level=0.95` constructor kwargs
  on `Probit`, `Cloglog`, `NegativeBinomial`, `Tweedie` (incl. its `gaussian`/
  `gamma`/`inverse_gaussian` factories), and `Gamma`; validated against R
  `summary.glm`/`summary.lm`/`confint.default`.
- **`OLS(alias_tolerance=1e-7)` / `WLS(alias_tolerance=1e-7)`** — configurable
  R `lm`-style rank-deficiency (aliasing) tolerance, also available on
  `ps.ols`/`ps.wls`/`ps.ols_summary`/`ps.wls_summary`/`ps.ols_predict`/
  `ps.wls_predict` and their formula wrappers; default unchanged.
- **`LARS.adj_r_squared` / `.mse` / `.rmse`** getters (R `summary(lm())`
  convention, `df = active coefficients + intercept`).
- **Not exposed (by design):** `TestResult` (every test class already has
  `to_dict()`/`summary()` via `ergonomics.rs`; reversible later via a
  `.to_test_result()` per-class wrapper over the upstream `From` impls) and
  the AID heuristic `compute_aid`/`compute_aid_anomalies` (redundant with the
  richer IC-based `Aid`/`AidClassifier` PyModel, which upstream says this
  complements rather than replaces).

### Changed

- **Python 3.9 introspection** — public expression builders now use PEP 604
  annotations (under `from __future__ import annotations`), so on Python 3.9
  `typing.get_type_hints()` no longer resolves for most builders; it still
  resolves on 3.10+. Runtime behaviour, signatures, and the `.pyi` stubs are
  unchanged.
- **CI / tooling** — a pinned ruff lint gate (`ruff check .`, ruff 0.16.8)
  over the whole repo, a wheel-bundling drift guard, and a version-alignment
  test across every version source.
- **`ps.fisher_exact`** output struct gains trailing `ci_lower` / `ci_upper`
  fields (Woolf/logit interval). `statistic` and `p_value` are unchanged in
  name, order, and value.
- **`ps.mann_whitney_u` / `ps.wilcoxon_signed_rank`** output structs gain
  trailing `estimate`, `ci_lower`, `ci_upper` fields (Hodges-Lehmann estimate
  and interval, `NaN` unless `conf_level` is given, matching R
  `wilcox.test(conf.int = TRUE)`). `statistic` and `p_value` are unchanged in
  name, order, and value — code that unnests the struct will see three more
  trailing columns.

### Behaviour changes (results now match R)

- **Statistics** (`anofox-statistics` 0.4.3–0.4.6): Shapiro-Wilk now uses R's
  exact `swilk.c` coefficients for n ≤ 11; Kendall's tau uses tie-corrected
  variance (tau-b); Mann-Whitney / Wilcoxon no longer apply a continuity
  correction at the null centre, and report p = 1 when all observations are
  tied; `binom_test` uses the exact Clopper-Pearson interval and R's relative
  tolerance for the exact two-sided p-value; proportion and Fisher intervals
  use a qnorm-based calculation with R's continuity correction, and one-sided
  alternatives now produce one-sided intervals; the exact two-sided
  Mann-Whitney p-value is computed correctly (previously capped at 1 above the
  mean); constant input data now produces a NaN p-value (t-test, ANOVA,
  Brown-Forsythe, Yuen, Pearson) instead of crashing; NaN input to the test
  classes raises `ValueError` ("non-finite value") instead of panicking,
  ±Inf is ranked the way R ranks it, and Inf − Inf pairs are dropped (the
  expression builders already drop non-finite values first, so this only
  affects direct test-class use).
- **Regression** (`anofox-regression` 0.5.14–0.5.16): linear-solver
  log-likelihood / AIC / AICc / BIC now equal R's `logLik.lm` for OLS, WLS,
  Ridge, Huber, ElasticNet, BLS/NNLS, PLS, and RLS; no-intercept R² / adjusted
  R² / F-statistic use the uncentred TSS; Ridge standard errors are sandwich
  SEs, and t-statistics/p-values are unavailable (`NaN` in `ridge_summary`)
  for `lambda > 0`; Ridge prediction intervals use the sandwich variance
  factor; a constant column in a design without an intercept is now kept as
  the intercept rather than producing a singular fit; RANSAC's reported
  statistics are those of the inlier-only OLS fit — `n_observations` is the
  inlier count, inliers are selected by `|r| <= threshold`, and a constant
  response now fits; Poisson / Negative Binomial log-likelihood is the full
  family log-likelihood (NegBin's AIC counts `theta` as a parameter only when
  it is estimated); GLMM Poisson/binomial `log_likelihood` includes the
  saturated-model term; Tweedie / Gamma standard errors use the Pearson
  dispersion, and log-likelihood / AIC / BIC are `NaN` unless `var_power` is
  0, 1, 2, or 3 — the default `var_power=1.5` now reports `NaN` `aic`/`bic`;
  Negative Binomial standard errors use dispersion 1 by default (matching
  `MASS::glm.nb()`; opt into Pearson dispersion with
  `estimate_dispersion=True`); NegBin's `theta` is now the exact ML estimate,
  and zero counts no longer produce negative deviances; WLS with constant
  non-unit weights now scales the way R's `lm(weights=)` does; one-feature
  Theil-Sen is the classical pairwise-median estimator, and rank-deficient
  designs are now aliased instead of failing; quantile regression now reaches
  the exact LP optimum; GLMs with a constant column plus an intercept now
  alias the constant column.
- **Statistics** (`anofox-statistics` 0.4.5 / 0.4.6): the `MannWhitneyU` /
  `WilcoxonSignedRank` Hodges-Lehmann estimate and confidence interval now
  follow R `wilcox.test(conf.int = TRUE)` — a root-found asymptotic interval
  with the continuity correction applied, one-sided intervals for one-sided
  alternatives, and the signed-rank interval computed on `x - y`; `exact=True`
  is now honoured only for `n1 * n2 <= 10,000` (rank sum) or `<= 300` non-zero
  differences (signed rank) — larger samples fall back to the normal
  approximation instead of overflowing; `mcnemar_exact` p-values now come from
  the binomial CDF (matching R `binom.test(b, b + c, 0.5)`), fixing `NaN`
  results for large discordant-pair counts.
- **Regression** (`anofox-regression` 0.5.19–0.5.21): `OLS` / `WLS` alias
  rank-deficient designs the way R's `lm` does (`dqrdc2`, relative tolerance
  1e-7) for every `solve_method` — the **later** of two exactly or
  near-exactly collinear columns gets a `NaN` coefficient (previously `qr`
  aliased the earlier column and `svd` returned a minimum-norm split across
  both collinear columns), and the aliasing decision is scale-independent;
  `WLS` without an intercept now reports standard errors from the reduced
  (non-aliased) fit. Every GLM `*_summary` expression (Binomial, Poisson,
  Negative Binomial, Tweedie, Gamma, Probit, Cloglog) now reports a finite
  intercept `std_error` / `statistic` / `p_value` (previously `NaN`), and
  Tweedie / Gamma also report per-coefficient `statistic` / `p_value`; probit
  standard errors use `statrs` `erfc` / `erfc_inv` and match R to full
  precision (previously off R in the 5th digit); GLM Wald p-values use the
  survival function and no longer underflow to `0`. `LARS` / `LassoLars` now
  alias the **later** of exactly collinear columns (previously
  platform-dependent).

### Fixed

- `ps.negative_binomial` / `ps.negative_binomial_summary` (and formula
  variants) now honour a fixed `theta`; previously it was silently
  re-estimated.
- No panics on NaN/±Inf input anywhere in the statistics layer.
- Exact rank-sum and signed-rank null distributions no longer overflow for
  larger samples (`n1 + n2 > ~62`, `n >= 64`).
- `mcnemar_exact` no longer returns `NaN` for more than ~1,074 discordant
  pairs.
- Removed O(n²) memory usage from the Mann-Whitney / Wilcoxon confidence
  intervals, Kendall's tau, distance correlation, the Wilcoxon TOST
  equivalence tests (which also no longer panic for `alpha > 0.5`), 1-D MMD,
  and 1-D energy distance.
- Removed O(n²) memory usage from the QR/SVD regression solvers, fixing
  out-of-memory failures on large-n designs.

### Added (Rust API)

For `rlib` consumers (all additive; no existing `*_fit` signature or input
index changed):

- New `*_fit` functions: `cohens_d_fit`, `cohens_d_one_sample_fit`,
  `rank_biserial_fit`, `matched_pairs_rank_biserial_fit`,
  `rank_biserial_from_u_fit`, `jarque_bera_fit`, `bootstrap_mean_ci_fit`,
  `bootstrap_ci_fit`, `fisher_exact_conditional_fit`.
- `negative_binomial_fit_with` / `negative_binomial_summary_fit_with`
  (`NegativeBinomialKwargs`), `negative_binomial_predict_fit_with`
  (`NegativeBinomialPredictKwargs`); `rls_fit_with` / `rls_summary_fit_with`
  (`RlsKwargs`), `rls_predict_fit_with` (`RlsPredictKwargs`).
- `binom_test_fit` / `prop_test_one_fit` / `prop_test_two_fit` /
  `fisher_exact_fit` now accept an optional trailing `conf_level` input — the
  old arity still works unchanged.
- New `*_fit` functions: `penalized_glm_fit`, `penalized_glm_summary_fit`,
  `penalized_glm_predict_fit` (`PenalizedGlmKwargs`, `PriorKwarg`), `aft_fit`,
  `aft_summary_fit`, `aft_predict_quantile_fit`, `aft_predict_median_fit`,
  `aft_predict_survival_fit`, `aft_predict_cdf_fit` (`AftKwargs`), plus the
  shared helpers `parse_penalized_glm_family`, `prior_spec_from_parts`,
  `parse_vcov_type`, `parse_aft_distribution`, and the output-dtype builders
  `inference_summary_output_dtype` / `rank_location_output_dtype`.
- `mann_whitney_u_fit` / `wilcoxon_signed_rank_fit` keep their existing input
  contract unchanged and now return the widened (5-field) struct.
- New `*_fit` functions: `p_adjust_fit`, `ptukey_fit`, `qtukey_fit`,
  `tukey_hsd_fit`, `pairwise_t_test_fit`, `dunn_test_fit` (post-hoc tests;
  `src/expressions/posthoc.rs`).
- `eb_shrink_fit` (empirical-Bayes shrinkage; `src/expressions/shrinkage.rs`).
- `augment_fit` + `AugmentKwargs` (one combined row-aligned diagnostics
  function for all nine `Augmentable` models; `src/expressions/regression.rs`).
- `ols_fit_with` / `wls_fit_with` / `ols_summary_fit_with` /
  `wls_summary_fit_with` / `ols_predict_fit_with` / `wls_predict_fit_with`
  (`LinearAliasKwargs` / `LinearAliasPredictKwargs`) — additive
  `alias_tolerance` kwargs shim; the positional `ols_fit`/`wls_fit`/
  `ols_summary_fit`/`wls_summary_fit`/`ols_predict_fit`/`wls_predict_fit`
  signatures are unchanged and delegate with the default tolerance.

### Dependencies

- `anofox-statistics` 0.4.2 → 0.4.7.
- `anofox-regression` 0.5.13 → 0.5.22 — the 0.5.16 penalized GLM and AFT
  survival solvers are now exposed (see Added).
- `anofox-statistics` and `anofox-regression` are pinned exactly (`=0.4.7` /
  `=0.5.22`, commit `d0accad`) for this release. The 0.4.7 / 0.5.17–0.5.22
  additions named above (post-hoc tests, `p_adjust`, `ptukey`/`qtukey`,
  `augment`, `model_info`, GLMM NegBin/Gamma/Tweedie families, offsets,
  per-factor random slopes, empirical-Bayes shrinkage, GLM/OLS/WLS intercept
  inference getters, `alias_tolerance`, LARS fit statistics) are now fully
  exposed in this release. Newer upstream releases (`anofox-statistics` 0.4.8+ /
  `anofox-regression` 0.5.23+) are deferred to v0.9.0.

## [0.7.0] - 2026-09-20

Ergonomics, adoption & documentation release. Additive and backward-compatible —
no breaking changes. Focuses on making the full v0.6.0 API surface best-in-class
to adopt and use: type-safe, ergonomic to consume, clear on errors, and thoroughly
documented.

### Added

- **Type safety** — the package now ships a `py.typed` marker and `.pyi` type
  stubs for every Rust-bound model and test class, so IDEs and type checkers
  (mypy/pyright) resolve accurate constructor, method, and getter signatures. The
  Polars expression builders and formula helpers are fully annotated. A CI drift
  guard keeps the stubs in sync with the runtime API.
- **Result ergonomics** — every model/test class gains `.to_dict()`, `.summary()`,
  and an informative `__repr__`. New package-level helpers
  `polars_statistics.unnest(df, column=...)` and
  `polars_statistics.struct_to_dict(df, column=...)` flatten expression Struct
  results without manual `.struct.field()` extraction.
- **sklearn-style `score()`** — added uniformly across regressors (returns R²) and
  binary classifiers (returns mean accuracy), alongside consistent `fit`/`predict`.
- **`add_intercept`** — a canonical intercept keyword on the regression
  expressions and model constructors (see Deprecated).
- **Documentation** — new cookbook pages for robust/sparse regression
  (TheilSen, RANSAC, BayesianRidge, ARD, LARS, PassiveAggressive), GLM/smoother/
  streaming models (Gamma, GLMM, PSpline, MomentAccumulator), and the ANOVA
  family; a model-selection decision matrix; a migration guide; an
  sklearn-migration guide; and an adoption-focused README refresh.

### Changed

- **Contextual errors** — calling a method on an unfitted model now raises an
  error naming the model and the required `.fit(...)` call (type unchanged:
  `RuntimeError`). Regressor `fit` paths validate input shapes up front and raise
  actionable `ValueError`s for empty input, row mismatches, and rank-deficient
  designs, instead of opaque failures or panics.

### Deprecated

- **`with_intercept`** is deprecated in favor of `add_intercept` across the
  regression expressions and model constructors. `with_intercept` still works and
  emits a `FutureWarning`; removal is not scheduled for this release. Passing both
  keywords raises. (Classes that use `fit_intercept` — BayesianRidge, ARD, LARS —
  are unchanged.)

## [0.6.0] - 2026-08-17

### Added

- **New statistics API** (`anofox-statistics` 0.4.1 → 0.4.2):
  - `one_way_anova` — one-way ANOVA with Fisher and Welch variants; returns
    F-statistic, degrees of freedom, p-value, sums of squares, and η² effect size.
  - `two_way_anova` — two-way ANOVA with A×B interaction term; partitions variance
    into main effects (A, B) and interaction (A×B).
  - `repeated_measures_anova` — repeated-measures ANOVA with Mauchly's sphericity
    test and Greenhouse-Geisser / Huynh-Feldt ε corrections.
  - `energy_distance_nd` — multivariate energy distance for two multivariate samples
    (generalization of `energy_distance` to arbitrary dimension).
  - `icc` — intraclass correlation with real matrix-input contract; replaced the
    previous all-NaN stub (see Breaking Changes).
- **New regression model classes** (`anofox-regression` 0.5.4 → 0.5.13):
  - **GLM family:** `Gamma` (log link, positive data), `GLMM` (generalized linear
    mixed model with random intercepts), `PSpline` (penalized B-spline smoother).
  - **Robust / sparse linear:** `TheilSen` (median-of-slopes, ~29% breakdown point),
    `RANSAC` (random sample consensus), `BayesianRidge` (evidence-maximisation
    hyperparameter tuning), `ARD` (automatic relevance determination with per-feature
    precision), `LARS` (least angle regression with full path), `PassiveAggressive`
    (online PA/PA-I/PA-II regression).
  - **Online learning:** `MomentAccumulator` — accumulates sufficient statistics
    (XᵀX, Xᵀy) from streaming batches; pass to `OLS.fit_from_accumulator` or
    `Ridge.fit_from_accumulator`.
  - **HC-robust inference:** `Ridge.hc_inference(X, y, hc_type)` — HC0–HC3
    sandwich standard errors for Ridge fits.
  - **GLM diagnostic expressions** for Gamma GLM fits:
    `gamma_dispersion_deviance`, `gamma_dispersion_pearson`,
    `gamma_pearson_chi_squared`,
    `gamma_standardized_pearson_residuals`,
    `gamma_standardized_deviance_residuals`.

### Changed

- Updated `anofox-statistics` dependency 0.4.1 → **0.4.2**.
- Updated `anofox-regression` dependency 0.5.4 → **0.5.13**.
- **Column-pivot correctness fix** (inherited from `anofox-regression` 0.5.13):
  OLS, WLS, and NNLS models trained on differently-scaled designs (e.g. one predictor
  in units of thousands while another is in units of ones) now return correct
  coefficients. The previous release could pivot to the wrong column when building the
  design matrix, causing coefficients to be assigned to the wrong predictor.

### Breaking Changes

- **`icc` new contract:** the expression now accepts one column per rater
  (`ps.icc("rater1", "rater2", "rater3", icc_type="icc3")`) and computes real
  ICC values validated against R's `irr::icc()`. The old single-column stub always
  returned NaN and is removed. Update call sites to pass all rater columns explicitly.

### Known Limitations

- `WLS.hc_inference` raises `NotImplementedError` — heteroscedasticity-consistent
  inference is not yet implemented for WLS; use `OLS.hc_inference` or
  `Ridge.hc_inference` as alternatives.
- `icc` matrix-input contract change: code passing only a single column to `ps.icc()`
  must be updated to pass one column per rater.

---

## [0.5.0] - 2026-05-28

### Added

- **Hybrid crate (Rust + Python)** — `polars-statistics` now builds as both a
  `cdylib` (Python plugin) and an `rlib` (Rust dependency). Every Polars
  expression has a public `<name>_fit` Rust entry point in
  `polars_statistics::expressions`. New `python` Cargo feature gates the
  pyo3 / numpy / pymodels surface; downstream Rust crates use
  `default-features = false`. (#13)
- **New regression model wrappers**:
  - `Huber` — M-estimator robust to outliers; class + `huber()` expression. (#14)
  - `LogisticRegression` — sklearn-style API with `predict_proba`,
    `decision_function`, `score`, `penalty="l2"`, `C` kwarg. Distinct from
    the existing `Logistic` wrapper. (#14)
  - `PLS` — Partial Least Squares with `transform()` for the latent space;
    class + `pls()` expression. (#19)
- **Penalized IRLS `lambda_` kwarg** on the GLM PyClass models — `PyLogistic`,
  `PyPoisson`, `PyNegativeBinomial`, `PyTweedie`, `PyProbit`, `PyCloglog`
  (the expression layer already supported it). (#15)
- **ALM expression parity with `PyALM`** — all 25 distributions reachable
  from `ps.alm(...)`, plus `loss`, `link`, `role_trim`, and
  `extra_parameter` kwargs. (#16)
- **Summary / predict completeness** — added the matching expressions for
  families that previously only had a base fit (#18):
  - `quantile_summary`, `quantile_predict`
  - `isotonic_predict`
  - `lm_dynamic_predict`
- **Diagnostics toolkit** (#17 + #27):
  - Multicollinearity: `vif`, `generalized_vif`, `high_vif_predictors`
  - OLS residual battery: `standardized_residuals`,
    `studentized_residuals`, `externally_studentized_residuals`,
    `residual_outliers`
  - GLM residuals (logistic + Poisson): `*_pearson_residuals`,
    `*_deviance_residuals`, `*_working_residuals` for each family
  - Influence / leverage: `leverage`, `cooks_distance`, `dffits`,
    `influential_cooks`, `influential_dffits`, `high_leverage_points`
  - Goodness of fit: `pearson_chi_squared_logistic`,
    `pearson_chi_squared_poisson`
- **Documentation**:
  - Sweep of the README and mkdocs site to cover every v0.5.0 addition.
  - New "Use from Rust" section + `examples/rust_wls.rs` walking through
    the rlib path.

### Changed

- Updated `anofox-regression` dependency to v0.5.4 (introduces
  `HuberRegressor` and the sklearn-style `LogisticRegression`)
- Updated `anofox-statistics` dependency to v0.4.1
- Python `__version__` caught up from 0.3.0 → 0.5.0 (was lagging two
  minor versions behind the wheel metadata)

### Backwards compatibility

Additive. `PyLogistic` is unchanged — the new sklearn-style
`LogisticRegression` is a separate class. The `alm()` expression's input
contract grew but all existing keyword-only callers continue to work
because the new kwargs default to `None` / `"likelihood"`.

## [0.4.0] - 2026-01-17

### Added

- **Robust Regression**:
  - `quantile` - Quantile regression (median and arbitrary quantiles)
  - `isotonic` - Isotonic (monotonic) regression using PAVA algorithm
  - `Quantile` and `Isotonic` model classes for scikit-learn-style API

- **Regression Diagnostics**:
  - `condition_number` - Detect multicollinearity via condition number analysis
  - `check_binary_separation` - Detect complete/quasi-complete separation in logistic regression
  - `check_count_sparsity` - Detect sparsity issues in Poisson/count regression

- **Conda-forge Support**:
  - Added conda-forge recipe for `conda install polars-statistics`
  - CI workflow for conda package building and testing

- **Documentation**:
  - Reorganized API documentation into modular structure
  - Added detailed descriptions for all statistical tests
  - New docs for TOST equivalence tests, correlation, categorical tests, and forecast comparison

### Changed

- Updated `anofox-regression` dependency to v0.5.1
- Updated `pyo3` to v0.27
- Updated `faer` to v0.23.2
- Improved cross-platform test compatibility for GLM functions

## [0.3.0] - 2024-12-22

### Added

- **TOST Equivalence Tests** (10 functions):
  - `tost_t_test_one_sample` - One-sample equivalence test
  - `tost_t_test_two_sample` - Two-sample equivalence test
  - `tost_t_test_paired` - Paired samples equivalence test
  - `tost_correlation` - Correlation equivalence test (Pearson/Spearman)
  - `tost_prop_one` - One-proportion equivalence test
  - `tost_prop_two` - Two-proportion equivalence test
  - `tost_wilcoxon_paired` - Non-parametric paired equivalence test
  - `tost_wilcoxon_two_sample` - Non-parametric two-sample equivalence test
  - `tost_bootstrap` - Bootstrap-based equivalence test
  - `tost_yuen` - Trimmed means equivalence test

- **Correlation Tests** (7 functions):
  - `pearson` - Pearson correlation with confidence intervals
  - `spearman` - Spearman rank correlation
  - `kendall` - Kendall's tau (variants a, b, c)
  - `distance_cor` - Distance correlation (detects nonlinear relationships)
  - `partial_cor` - Partial correlation controlling for covariates
  - `semi_partial_cor` - Semi-partial (part) correlation
  - `icc` - Intraclass correlation coefficient

- **Categorical Tests** (13 functions):
  - `binom_test` - Exact binomial test
  - `prop_test_one` - One-sample proportion test
  - `prop_test_two` - Two-sample proportion test
  - `chisq_test` - Chi-square test for independence
  - `chisq_goodness_of_fit` - Chi-square goodness of fit test
  - `g_test` - G-test (likelihood ratio test)
  - `fisher_exact` - Fisher's exact test for 2x2 tables
  - `mcnemar_test` - McNemar's test for paired proportions
  - `mcnemar_exact` - McNemar's exact test
  - `cohen_kappa` - Cohen's Kappa for inter-rater agreement
  - `cramers_v` - Cramer's V for association strength
  - `phi_coefficient` - Phi coefficient for 2x2 tables
  - `contingency_coef` - Contingency coefficient (Pearson's C)

- Comprehensive test suite for all new statistical tests

### Changed

- Updated `anofox-statistics` dependency to v0.4.0
- Updated `anofox-regression` dependency to v0.4.0

## [0.2.0] - 2024-12-15

### Added

- **R-style Formula Syntax**:
  - `ols_formula`, `ridge_formula`, `elastic_net_formula`, etc.
  - Support for polynomial terms: `poly(x, 2)`
  - Support for interactions: `x1 * x2` expands to `x1 + x2 + x1:x2`
  - Support for explicit transforms: `I(x^2)`

- **Summary Functions** for tidy coefficient output:
  - `ols_summary`, `ridge_summary`, `elastic_net_summary`
  - `wls_summary`, `rls_summary`, `bls_summary`
  - `logistic_summary`, `poisson_summary`, `negative_binomial_summary`
  - `tweedie_summary`, `probit_summary`, `cloglog_summary`, `alm_summary`
  - Returns: term, estimate, std_error, statistic, p_value

- **Prediction Functions** with intervals:
  - `ols_predict`, `ridge_predict`, `elastic_net_predict`, etc.
  - Support for confidence and prediction intervals
  - Configurable confidence level

- **Additional Regression Models**:
  - `WLS` - Weighted Least Squares
  - `RLS` - Recursive Least Squares
  - `BLS` - Bounded Least Squares
  - `NNLS` - Non-negative Least Squares

- **GLM Models**:
  - `Logistic` - Logistic regression
  - `Poisson` - Poisson regression
  - `NegativeBinomial` - Negative binomial regression
  - `Tweedie` - Tweedie regression
  - `Probit` - Probit regression
  - `Cloglog` - Complementary log-log regression

- **ALM (Augmented Linear Model)**:
  - Support for 24+ distributions (normal, laplace, cauchy, student-t, etc.)
  - Robust regression alternatives

- **Dynamic Models**:
  - `LmDynamic` - Dynamic linear model with forgetting factor
  - `lm_dynamic` expression for rolling regression

- **Demand Classification**:
  - `Aid` - Automatic Item-level Demand classification
  - `aid` and `aid_anomalies` expressions
  - Based on Kolassa (2025) methodology

- **Model Classes for Statistical Tests**:
  - `TTestInd`, `TTestPaired` - t-test classes
  - `BrownForsythe`, `YuenTest` - variance/robust tests
  - `MannWhitneyU`, `WilcoxonSignedRank`, `KruskalWallis`, `BrunnerMunzel`
  - `ShapiroWilk`, `DAgostino` - normality tests

- **Forecast Comparison Tests**:
  - `diebold_mariano` - Diebold-Mariano test
  - `clark_west` - Clark-West test
  - `spa_test` - Superior Predictive Ability test
  - `model_confidence_set` - Model Confidence Set
  - `mspe_adjusted` - MSPE-adjusted test
  - `permutation_t_test` - Permutation t-test

- **Modern Distribution Tests**:
  - `energy_distance` - Energy distance test
  - `mmd_test` - Maximum Mean Discrepancy test

- **Bootstrap Methods**:
  - `StationaryBootstrap` - Stationary bootstrap for time series
  - `CircularBlockBootstrap` - Circular block bootstrap

### Changed

- Renamed `regress-rs` dependency to `anofox-regression`
- Improved documentation with API reference

## [0.1.0] - 2024-11-01

### Added

- Initial release of polars-statistics

- **Core Statistical Tests**:
  - `ttest_ind` - Independent samples t-test
  - `ttest_paired` - Paired samples t-test
  - `brown_forsythe` - Brown-Forsythe test for variance equality
  - `yuen_test` - Yuen's test for trimmed means

- **Non-parametric Tests**:
  - `mann_whitney_u` - Mann-Whitney U test
  - `wilcoxon_signed_rank` - Wilcoxon signed-rank test
  - `kruskal_wallis` - Kruskal-Wallis H test
  - `brunner_munzel` - Brunner-Munzel test

- **Distributional Tests**:
  - `shapiro_wilk` - Shapiro-Wilk normality test
  - `dagostino` - D'Agostino-Pearson normality test

- **Regression Models**:
  - `OLS` - Ordinary Least Squares
  - `Ridge` - Ridge regression
  - `ElasticNet` - Elastic Net regression
  - Expression API: `ols`, `ridge`, `elastic_net`

- **Polars Integration**:
  - Full support for `group_by` aggregations
  - Full support for `over` window functions
  - Lazy evaluation support
  - Struct output for all statistical results

- **Performance**:
  - Rust-powered with zero-copy data transfer
  - SIMD-optimized linear algebra via faer
  - Automatic parallelization for group operations

[Unreleased]: https://github.com/DataZooDE/polars-statistics/compare/v0.15.0...HEAD
[0.15.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.14.1...v0.15.0
[0.14.1]: https://github.com/DataZooDE/polars-statistics/compare/v0.14.0...v0.14.1
[0.14.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.11.0...v0.14.0
[0.11.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/DataZooDE/polars-statistics/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/DataZooDE/polars-statistics/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/DataZooDE/polars-statistics/releases/tag/v0.1.0
