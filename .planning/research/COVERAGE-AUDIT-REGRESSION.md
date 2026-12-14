# Coverage Audit: anofox-regression 0.12.2 → polars-statistics Python API

**Audited:** 2026-12-14 (read-only; nothing built)
**Upstream:** `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/anofox-regression-0.12.2/src`, cited below as `U:` (solver files are relative to `U:solvers/` unless the path says otherwise).
**Fixture repo:** `~/projects/rust/anofox-regression`. **Caveat:** that checkout's HEAD is `v0.11.0-6-g3602190`, not the `v0.12.2` tag. Fixture names below come from HEAD, and before porting a test, check that the file exists at `v0.12.2` with `git show v0.12.2:tests/<file>`.
**Downstream:** polars-statistics `main` @ `5cb82ef`. It pins `anofox-regression = "=0.12.2"` with no extra features (`Cargo.toml:57`).
**Legend:** **Py** = PyModel class in `src/pymodels/`. **Ex** = Polars expression in `src/expressions/` + `python/polars_statistics/exprs/`.

Each row below is one **capability**: an estimator plus its builder options, a group of fitted-model accessors, or a free function. One row can cover several upstream methods, so the counts measure capabilities, not symbols.

---

## 1. Summary

| Upstream module (inventory section) | EXPOSED | PARTIAL | MISSING | Notes |
|---|---:|---:|---:|---|
| §2.1 solvers: ols, wls, ridge, elastic_net, lars, bayesian, bls, huber, quantile(+inference), theil_sen, ransac, rls, passive_aggressive, isotonic, pspline, pls | 21 | 4 | 21 | Mostly exposed. Gaps are accessors and options: quantile inference, paths, `na_action`, loadings. |
| §2.2 solvers: lowess, path, cv, suff_stats/moments, eb_shrink, aid, lm_dynamic, alm, traits | 5 | 3 | 15 | path/cv/lowess are entirely missing |
| §2.3 solvers: classic GLMs (logistic, binomial, poisson, negbin, gamma, tweedie) | 8 | 6 | 8 | Missing `vcov`, offset, `na_action`, binomial weights, NB theta controls |
| §2.4 solvers: penalized_glm, glmm, aft | 3 | 4 | 9 | GLMM n_agq/AIC/residuals; PenalizedGLM augment/predict_se; AFT cluster vcov/residuals |
| §2.5 solvers: multinomial, ordinal, continuation_ratio, gls, mediation, pentrace | 0 | 0 | 18 | Whole estimators missing |
| §2.6 core (links, families, prediction/interval types, NaAction) | 4 | 1 | 1 | |
| §2.7 diagnostics | 11 | 5 | 9 | All 9 missing rows are accuracy indexes plus BKW |
| §2.8 inference | 7 | 1 | 10 | Missing: Wald anova.rms, LR/score tests, pooling, fastbw, approximation, GLM cluster vcov |
| §2.9 design / effects / splines | 0 | 0 | 13 | Need a `TermMap`/`ModelSpec` |
| §2.10 survival / validation / imputation / reduction / transform / utils | 1 | 0 | 30 | Only `LM_ALIAS_TOLERANCE` is exposed |
| **Total (rows in §2)** | **60** | **24** | **134** | 218 capability rows. 28 % exposed, 11 % partial, 61 % missing. |

The rows in §2 are condensed: one row can merge several builder options or accessors. A finer-grained recount, with one row per accessor group per estimator, gives **99 EXPOSED / 34 PARTIAL / 159 MISSING**. The proportions are about the same either way.

The estimators that already exist are well covered. Two kinds of gap make up most of the missing count:

- **Whole families that were never exposed.** These were deferred as FAM-01/02/03/07/08 in `REQUIREMENTS.md`: survival/Cox, ordinal/multinomial/CR/GLS, the rms toolkit, paths/CV/mediation, and persistence.
- **A long tail of accessors and builder options on existing classes.** Examples are `vcov`, offset, `na_action`, residual accessors, `IterativeFit`, and loadings.

Almost every missing family has an R reference script upstream (§4).

**Excluded as internals.** The following are not counted:
- Numeric and implementation helpers: `numeric::*` (crate-private), `glm_weights::PriorWeights`, `fit_stats::LinearFitStats`, the internal penalized-GLM types (`Design`/`DesignSpec`/`IrlsConfig`/`NormalEquations`/`DiagonalPenalty`/`DispersionRule`/`EngineFit`), `JointHuber`, `glmm_satterthwaite` (all `pub(crate)`), `SplitMix64`/`PairwiseSlopes`, the ALM cost/gradient structs, `Posterior`/`RidgeSvd`, `LazyFactor`, the `suff_stats::Reader`, and `inference::prediction::compute_*_inverse*`.
- Utilities: `utils::matrix` helpers (`detect_constant_columns*`, `center_*`, `lm_alias_columns`, `solve_on_kept_columns`).
- Error enums (`*Error`, `RegressionError`, `DegenerateData`; downstream already maps these in `pymodels/errors.rs`).
- Trait plumbing (`Regressor`/`FittedRegressor`, `HasModelInfo`, `GroupedRegressor`, `SurvivalRegressor`, `LikelihoodFit`).
- Column-major duplicates of builders: `penalized_glm::fit_*`/`*Options` and `aft::fit_aft`.

---

## 2. Per-capability inventory

### 2.1 Linear / robust / online solvers

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| OLS builder: intercept, inference, conf level, solve_method, alias_tolerance | ols.rs:1275-1308 | EXPOSED | Py `OLS`, Ex `ps.ols` |
| OLS `rank_tolerance` | ols.rs:1293 | MISSING | — |
| OLS/WLS/Ridge/ElasticNet `na_action` (omit/exclude/fail/pass) | ols.rs:1315, wls.rs:1016, ridge.rs:1059, elastic_net.rs:555 | MISSING | Downstream has its own `null_policy`, which does no `na.exclude` padding. Fixtures: `issue176_na_action.rs`, `issue205_na_exclude.rs`, `generate_na_exclude_validation.R` |
| OLS `fit_from_accumulator` | ols.rs:279 | EXPOSED | `OLS.fit_from_accumulator` |
| OLS/Ridge/WLS `fit_from_moments` / `fit_from_state` + `SufficientStats` (push/merge/to_bytes) | ols.rs:141,263; ridge.rs:322,486; wls.rs:115; suff_stats.rs:99-542 | MISSING | `issue122_sufficient_stats.rs` (no R) |
| OLS fitted: variance_factor, vcov, leverage_new, cluster_vcov, hc_* | ols.rs:995-1242 | EXPOSED | `OLS.*` |
| WLS builder (weights, intercept, inference, alias_tol) | wls.rs:979-1009 | EXPOSED | Py `WLS`, Ex `ps.wls` |
| WLS `solve_method` | wls.rs:1003 | PARTIAL | Available on the expression only, not on Py `WLS` |
| WLS fitted vcov/cluster/hc/variance_factor | wls.rs:785-843 | EXPOSED | `WLS.*` |
| Py WLS result getters (residuals, fitted, adj R², mse, F, aic/bic, loglik, n_obs) | — | PARTIAL | `OLS` has these getters; `WLS` does not |
| WLS `weights()` | wls.rs:859 | MISSING | trivial |
| Ridge builder (lambda, intercept, inference, conditioning_aware) | ridge.rs:1009-1049 | EXPOSED | Py `Ridge`, Ex `ps.ridge` |
| Ridge `solve_method` | ridge.rs:1041 | PARTIAL | Available on the expression only |
| Ridge/ElasticNet `lambda_scaling` | ridge.rs:1023, elastic_net.rs:535 | MISSING | `r_validation_regression_tight.rs` |
| Ridge `select_lambda`/`with_conditioning`/`gram_condition_number` | ridge.rs:54-132 | PARTIAL | Only through the `conditioning_aware` flag |
| Ridge fitted: lambda, variance_factor, loo, leverage_new | ridge.rs:807-921 | EXPOSED | `Ridge.*` |
| Ridge fitted `vcov` | ridge.rs:914 | MISSING | `issue37_ridge_inference.rs` |
| Ridge/ElasticNet `path` / `cv_path` | ridge.rs:443,454; elastic_net.rs:245,256 | MISSING | `r_validation_reg_path.rs`, `r_validation_cv_mae.rs` |
| ElasticNet builder (lambda, alpha, intercept, max_iter, tol) | elastic_net.rs:513-548 | EXPOSED | Py `ElasticNet`, Ex `ps.elastic_net`/`ps.lasso` (the expressions have no max_iter/tol) |
| ElasticNet `n_nonzero` | elastic_net.rs:394 | MISSING | trivial |
| LARS builder (method, intercept, n_nonzero, alpha, standardize) + `alphas` | lars.rs:740-763, 641 | EXPOSED | Py `LARS` (no expression) |
| LARS `coefs_path`, `active`, `path` | lars.rs:646-675 | MISSING | `r_validation_lars_path.rs` |
| BayesianRidge builder + alpha/lambda/sigma_diag/predict_std/credible_intervals | bayesian.rs:546-667 | EXPOSED | Py `BayesianRidge` |
| BayesianRidge `sigma`, `log_marginal_likelihood` | bayesian.rs:554,568 | MISSING | `r_validation_bayesian.rs` |
| ARD builder + alpha/lambdas/predict_std/credible_intervals | bayesian.rs:863-978 | EXPOSED | Py `ARD` |
| ARD `kept_features`, `sigma`, `sigma_diag` | bayesian.rs:871-879 | MISSING | `r_validation_bayesian.rs` |
| BLS builder (scalar bounds) + `nnls` | bls.rs:82, 623-662 | EXPOSED | Py `BLS`, Ex `ps.bls`/`ps.nnls` |
| BLS per-feature `lower_bounds`/`upper_bounds` vectors | bls.rs:641,648 | MISSING | `issue191_bls.rs`, `generate_bls_validation.R` |
| Huber builder (incl. scale_method Mad/Joint) + scale/outliers/epsilon | huber.rs:602-780 | EXPOSED | Py `Huber`, Ex `ps.huber` (no inference options on the expression) |
| Huber IRLS `weights` | huber.rs:623 | MISSING | `r_validation_huber.rs` |
| Quantile builder (tau, intercept, max_iter, tol, weights, alpha) + check_loss/pseudo_r² | quantile.rs:687-885 | EXPOSED | Py `Quantile`, Ex `ps.quantile` (no weights on the expression) |
| Quantile `epsilon` | quantile.rs:869 | MISSING | — |
| Quantile `inference(x,y,QuantileSe{Iid,Nid,Boot},level)` (SE/t/p/CI) | quantile.rs:718; quantile_inference.rs:39 | MISSING | `r_validation_quantile_inference.rs` (quantreg `summary.rq`) |
| `QuantileInference::predict_interval` | quantile_inference.rs:101 | MISSING | `r_validation_quantile_predict_interval.rs` |
| `quantile_process`, `hall_sheather_bandwidth`, `quantile_inference` free fns | quantile_inference.rs:146-172 | MISSING | `r_validation_quantile_inference.rs` |
| TheilSen builder (11 options, ci_method) + bootstrap_replicates | theil_sen.rs:1174-1283 | EXPOSED | Py `TheilSen` (no expression) |
| RANSAC builder + inlier accessors | ransac.rs:413-521 | EXPOSED | Py `RANSAC` |
| RLS builder + forgetting_factor | rls.rs:367, 565-584 | EXPOSED | Py `RLS`, Ex `ps.rls` |
| RLS online `update(x,y)`, `p_matrix` | rls.rs:372,385 | MISSING | `rls_tests.rs` (no R) |
| PassiveAggressive builder + partial_fit/PaState + IterativeFit | passive_aggressive.rs:213-444 | EXPOSED | Py `PassiveAggressive` |
| Isotonic builder (increasing, out_of_bounds) + thresholds | isotonic.rs:364-526 | EXPOSED | Py `Isotonic`, Ex `ps.isotonic` (`out_of_bounds` on Py only) |
| Isotonic `tolerance`, `weights` | isotonic.rs:512,518 | MISSING | `r_validation_isotonic.rs` |
| PSpline builder + edf/sigma2/lambda | pspline.rs:75-364 | EXPOSED | Py `PSpline` |
| PSpline `knots`, `covariance`, `eval`, `mean_se`, `from_parts` | pspline.rs:258-372 | MISSING | `r_validation_pspline.rs` (mgcv) |
| PLS builder + transform/explained_variance_ratio | pls.rs:555-751 | EXPOSED | Py `PLS`, Ex `ps.pls` |
| PLS `weights`, `x_loadings`, `y_loadings`, `scores`, `x_means`, `y_mean` | pls.rs:562-593 | MISSING | `r_validation_pls.rs` |

### 2.2 lowess / path / cv / eb_shrink / aid / lm_dynamic / alm / traits

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| `lowess(x,y,LowessOptions)` → `LowessFit` | lowess.rs:20-71 | MISSING | `r_validation_lowess.rs` |
| `lowess_smooth`, `lowess_smooth_weights` | lowess.rs:306,341 | MISSING | `issue204_lowess_smooth.rs` |
| `PathOptions`, `RegPath` (coefficients_at, predict), `CvPath` | path.rs:69-197 | MISSING | `r_validation_reg_path.rs` |
| `lambda_grid`, `fit_path`, `kfold_ids`, `cv_path` | path.rs:322-644 | MISSING | `r_validation_cv_mae.rs` (glmnet) |
| Fold generators (group/logo/stratified/stratified_group/quantile_strata) | cv.rs:75-284 | MISSING | `cv_splits_validation.rs` (sklearn) |
| `CvSplit`, time-series / group time-series splits | cv.rs:368-527 | MISSING | `cv_splits_validation.rs` |
| `CvMetric`, `cv_path_splits` | cv.rs:550,626 | MISSING | `r_validation_cv_mae.rs` |
| Nested CV (`nested_cv_path`, `NestedCvOptions`, `LambdaRule`) | cv.rs:696-898 | MISSING | none |
| `MomentAccumulator` | moments.rs:60-161 | EXPOSED | Py `MomentAccumulator` |
| `eb_shrink` + options/result | eb_shrink.rs:89-169 | EXPOSED | Ex `ps.eb_shrink` |
| Aid builder (threshold, detect_anomalies, ic) + classify/DemandClassification | aid.rs:83-814 | EXPOSED | Py `Aid`, Ex `ps.aid`/`ps.aid_anomalies` (no `ic` on the expression) |
| Aid `anomaly_alpha` | aid.rs:784 | MISSING | `r_validation_aid.rs` |
| aid heuristic: `compute_aid`, `compute_aid_anomalies`, `AidOptions`, `OutlierMethod` | aid/heuristic.rs:52-219 | MISSING | `aid_heuristic_parity.rs` (DuckDB parity) |
| `DemandDistribution::to_alm_distribution` | aid.rs:117 | MISSING | utility |
| LmDynamic builder (ic, distribution, lowess_span, …) + dynamic coefs/weights | lm_dynamic.rs:762-1115 | EXPOSED | Py `LmDynamic`, Ex `ps.lm_dynamic` |
| LmDynamic `auto_span`; fitted `distribution`/`model_specs`/`span`/`span_criterion` | lm_dynamic.rs:754-789, 1084 | MISSING | `r_validation_lm_dynamic.rs` |
| `InformationCriterion::compute` | lm_dynamic.rs:88 | MISSING | utility |
| ALM builder (25 distributions, 7 links, loss, role_trim, …) + distribution/link/scale | alm.rs:3145-3458 | EXPOSED | Py `ALM`, Ex `ps.alm` (no inference/max_iter/tol on the expression) |
| ALM `loss`, `extra_parameter`, `vcov` | alm.rs:3155-3171 | MISSING | `issue201_alm_vcov.rs`, `generate_alm_vcov_validation.R` |
| Py ALM `t_statistics`, CI | — | PARTIAL | Only SE, p, AIC and BIC are exposed |
| `alm::log_likelihood`, distribution/link helpers | alm.rs:194-435, 836 | MISSING | `issue202_alm_ic.rs` |
| `predict_with_interval` | traits.rs:275 | PARTIAL | Exposed on the `*_predict` expressions for ols/ridge/en/lasso/wls/rls/bls/nnls/alm. Missing on quantile/isotonic/lm_dynamic and on Py `.predict` |
| `IterativeFit` (converged/iterations) | traits.rs:310-320 | PARTIAL | Exposed on PA and the GLMs. Missing for Huber, Quantile, BayesianRidge, ARD, ALM, TheilSen |

### 2.3 Classic GLMs

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| LogisticRegressor builder (penalty None/L2, C, threshold, …) + predict/proba/decision | logistic.rs:160-329 | EXPOSED | Py `LogisticRegression`, Ex `ps.logistic_regression` |
| LogisticRegressor `vcov` | logistic.rs:152 | PARTIAL | Only SE/CI |
| `logistic_regression` expression inference options | — | PARTIAL | No `compute_inference`/`confidence_level` |
| Binomial links logit/probit/cloglog + builder (intercept, inference, level, max_iter, tol, lambda) | binomial.rs:130-140, 1191-1231 | EXPOSED | Py `Logistic`/`Probit`/`Cloglog`; Ex `ps.logistic/probit/cloglog` (+summary/predict/formula) |
| Binomial `weights` | binomial.rs:1256 | MISSING | `issue308_glm_weights.rs` |
| `offset` + `predict_with_offset` (binomial, poisson, negbin, gamma, tweedie) | binomial.rs:1245,972; poisson.rs:1145,866; negative_binomial.rs:1225,910; gamma.rs:214,101; tweedie.rs:1332,986 | MISSING (binomial, gamma, tweedie) / PARTIAL (poisson, negbin: via PenalizedGLM only) | `r_validation_glm.rs` offset cases |
| `error_on_non_convergence` (all classic GLMs) | e.g. binomial.rs:1267 | MISSING | — |
| `na_action` (all classic GLMs) | e.g. binomial.rs:1274 | MISSING | `issue176_na_action.rs` |
| Binomial predict_probability / predict_linear | binomial.rs:926,931 | EXPOSED | `Logistic.predict_proba/predict_linear`. Probit and Cloglog have no `predict_linear` (PARTIAL) |
| GLM pearson/deviance/working residual accessors | binomial.rs:938-964; poisson.rs:841-860; negative_binomial.rs:885-897; tweedie.rs:958-977 | PARTIAL | Logistic and Poisson have Py and Ex accessors. Probit/Cloglog/NB/Tweedie are reachable only via `augment`. Working residuals exist only as Ex |
| `predict_with_se` (PredictWithSe) | binomial.rs:991, poisson.rs:885, negative_binomial.rs:929, tweedie.rs:1019 | EXPOSED | Py `.predict_se`; Ex `*_predict(se=)` (`negative_binomial_predict` lacks `se=`) |
| GLM `vcov()` (binomial, poisson, negbin, gamma, tweedie) | binomial.rs:903, poisson.rs:806, negative_binomial.rs:851, gamma.rs:82, tweedie.rs:923 | MISSING | `r_validation_glm_vcov.rs` |
| `family()`, `prior_weights()` | binomial.rs:921,952 etc. | MISSING | trivial |
| Poisson builder (incl. weights, estimate_dispersion) + predict/dispersion | poisson.rs:829-1165 | EXPOSED | Py `Poisson`, Ex `ps.poisson` |
| Poisson identity/sqrt link | poisson.rs:89,94,1136 | PARTIAL | Only via `PenalizedGLM(link=)` |
| NegBin builder (theta, estimate_theta, dispersion) + theta | negative_binomial.rs:874, 1149-1247 | EXPOSED | Py `NegativeBinomial`, Ex `ps.negative_binomial` |
| NegBin `theta_max_iter`, `theta_tolerance`, `predict_linear`, `overdispersion_ratio` | negative_binomial.rs:879,903,1210,1216 | MISSING | `issue49_negbin_se.rs` |
| Gamma builder (weights, …) + predict_mu/eta | gamma.rs:87-222 | EXPOSED | Py `Gamma` |
| Gamma `link_power` | gamma.rs:208 | MISSING | `generate_gamma_validation.R` |
| Gamma fit/summary/predict as an expression | — | PARTIAL | No `ps.gamma()`. Only gamma diagnostics and `penalized_glm(family="gamma")` |
| Tweedie builder (presets, var_power, link_power, weights) + predict_mu | tweedie.rs:90-1342 | EXPOSED | Py `Tweedie` |
| Tweedie expression `link_power`; Py `predict_eta` | tweedie.rs:951 | PARTIAL | The expressions take only var_power |

### 2.4 PenalizedGLM / GLMM / AFT

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| PenalizedGLM families/links + builder (priors, vcov_type, offset, dispersion) + all accessors | penalized_glm/regressor.rs:25-588 | EXPOSED | Py `PenalizedGLM`, Ex `ps.penalized_glm*` |
| PenalizedGLM expression `vcov_type`/inference passthrough | exprs/regression.py:2608,4907 | PARTIAL | Hard-coded to "laplace" except in `_summary` |
| PenalizedGLM `augment`/`augment_with` | regressor.rs:538,547 | MISSING | `r_validation_augment_penalized_glm.rs` |
| PenalizedGLM `predict_se`/`predict_se_with_offset` | penalized_glm/predict.rs:36-108 | MISSING | `r_validation_predict_se.rs` |
| `GlmResult::cluster_vcov` (PenalizedGLM, AFT) | penalized_glm/robust.rs:35; aft/robust.rs:109,149 | MISSING | `r_validation_cluster.rs` |
| GLMM families + builder (random intercept/slopes/per-factor, offset, reml, satterthwaite) + fit/fit_crossed + accessors | glmm.rs:140-1941 | EXPOSED | Py `GLMM.*` (no expression) |
| GLMM `n_agq` (adaptive Gauss–Hermite quadrature) | glmm.rs:1958 | MISSING | `r_validation_glmm_nagq.rs` |
| GLMM `aic`, `bic`, `n_parameters`, `n_observations` | glmm.rs:1627-1658 | MISSING | `issue42_glmm_loglik.rs` |
| GLMM `fitted_values`, `fitted_population`, `residuals`, `pearson_residuals`, `df_residual` | glmm.rs:1744-1777 | MISSING | `r_validation_glmm_families.rs` |
| GLMM random-effect CIs (`random_effects_conf_int`, factor variants, `factor_random_effects_se_matrix`) | glmm.rs:1720-1736 | MISSING | `issue89_glmm_inference.rs` |
| GLMM `sd_random`/`var_random` | glmm.rs:1597,1602 | PARTIAL | Can be derived from `random_sd`/`random_cov` |
| GLMM as a grouped expression | — | MISSING (by design so far) | — |
| AFT distributions + builder + all accessors + predict_* | aft/regressor.rs:69-335 | EXPOSED | Py `AFT`, Ex `ps.aft*` |
| AFT expression `vcov_type` | — | PARTIAL | Hard-coded to "laplace" except in `aft_summary` |
| AFT `survival_curve(times[])`, `quantiles(probs[])` | aft/predict.rs:54-89 | PARTIAL | Only a scalar t or p per call |
| AFT `score_contributions`, `cluster_vcov`, `standardized_residuals`, `cox_snell_residuals` | aft/regressor.rs:185-248 | MISSING | no AFT-specific R fixture |

### 2.5 Estimators missing entirely

| Capability | Upstream | Status | R fixture |
|---|---|---|---|
| `MultinomialLogisticRegressor` builder (lambda, C, l1_ratio, weights, …) | multinomial_logistic.rs:750-795 | MISSING | `issue307_multinomial_logistic.rs` (sklearn only) |
| Multinomial fitted (classes, coef matrix, intercepts, predict_proba, decision, loglik, from_parts) | multinomial_logistic.rs:614-728 | MISSING | same |
| Ordinal builder (5 links, weights, offset, penalty/penalty_matrix) | ordinal.rs:185-230 | MISSING | `r_validation_ordinal.rs`, `r_validation_ordinal_penalty.rs` |
| Ordinal fitted inference (intercepts, coefs, SE/z/p, vcov, LR χ², AIC, effective df, levels) | ordinal.rs:960-1100 | MISSING | same |
| Ordinal robust (`vcov_sandwich`, `score_contributions`, `cluster_vcov`) | ordinal.rs:1124-1198 | MISSING | `r_validation_210_part10.rs` |
| Ordinal prediction (lp, exceedance/category probs, mean ± SE) | ordinal.rs:1210-1255 | MISSING | `r_validation_ordinal.rs` |
| Ordinal `predict_quantile(_ci)` | ordinal.rs:1407,1426 | MISSING | `r_validation_quantile_orm.rs` |
| `proportional_odds_score_test`, `xmean_ordinaly` | ordinal.rs:1289,1528 | MISSING | `r_validation_po_diagnostics.rs` |
| `cr_setup` | continuation_ratio.rs:42 | MISSING | `r_validation_continuation_ratio.rs` |
| ContinuationRatio builder (cohort_specific, weights) | continuation_ratio.rs:106-144 | MISSING | same |
| ContinuationRatio fitted (coefs, vcov, loglik, conditional/category probs) | continuation_ratio.rs:297-369 | MISSING | same |
| GLS builder: correlation (CS, AR1, CAR1, spatial ×4, unstructured), variance (ident/power/exp), REML/ML | gls.rs:205-241 | MISSING | `r_validation_gls.rs`, `r_validation_gls_210.rs` |
| GLS fitted (coef inference, σ, loglik/AIC/BIC, params, `var_cov_intervals`, residual types, predict ± SE, variogram) | gls.rs:1248-1388 | MISSING | same |
| `mediate` → ACME/ADE/total/prop. mediated | mediation.rs:293 | MISSING | `r_validation_mediation.rs` |
| `MediationOptions` (Bootstrap/Sobel/QuasiBayesian, Percentile/BCa, n_sims, seed, treat/control values) | mediation.rs:118-221 | MISSING | same |
| `PenaltySpec`, penalty matrices, `effective_df_by_term`, `penalty_grid` | pentrace.rs:29-159 | MISSING | `r_validation_pentrace.rs` |
| `pentrace` (ordinal/lrm) + `PentraceCriterion` | pentrace.rs:201-300 | MISSING | same |
| `penalized_ols`, `pentrace_ols` | pentrace.rs:347,421 | MISSING | same |

### 2.6 core

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| `BinomialLink` | core/link.rs:12 | EXPOSED | separate classes; `PenalizedGLM(link=)` |
| `PoissonLink` Log/Identity/Sqrt | core/poisson_link.rs:10 | PARTIAL | non-log links only via PenalizedGLM |
| `TweedieFamily` | core/family.rs:214-321 | EXPOSED | `Tweedie` |
| `PredictionType` | core/prediction.rs:8 | EXPOSED | `predict_se(scale=)`, `predict_type=` |
| `IntervalType` | core/prediction.rs:23 | EXPOSED | `interval=` |
| `NaAction` / `NaHandler` / `NaInfo` | core/na_action.rs:32-437 | MISSING | see the `na_action` rows above |

### 2.7 diagnostics

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| `augment`, `augment_with`, `Augment`, `ResidualType` | diagnostics/augment.rs:82-237 | EXPOSED | Ex `ps.augment(model=)`; Py `.augment()` on 10 classes |
| `augment_glm(_with)`, `AugmentSpec` | augment.rs:169,623,632 | EXPOSED (indirectly) | through the GLM PyModels |
| `press` | augment.rs:312 | PARTIAL | `OLS.press`, `WLS.press` only |
| `condition_number`, `condition_diagnostic`, `classify_condition_number` | condition_number.rs:25-293 | EXPOSED | Ex `ps.condition_number` |
| `variance_decomposition_proportions` (BKW) | condition_number.rs:320 | MISSING | `issue207_bkw.rs`, `generate_bkw_validation.R` |
| standardized/studentized/externally studentized residuals, `residual_outliers` | residuals.rs:8-92 | EXPOSED | Ex `ps.*_residuals`, `ps.residual_outliers` |
| GLM `pearson/deviance/working/response_residuals` (any family) | glm_residuals.rs:27-64 | PARTIAL | Logistic and Poisson only |
| `standardized_pearson/deviance_residuals`, `estimate_dispersion_*`, `pearson_chi_squared` | glm_residuals.rs:75-152 | PARTIAL | Gamma (and logistic/Poisson for χ²) only |
| `breusch_pagan` | heteroskedasticity.rs:44 | EXPOSED | Ex `ps.breusch_pagan` (always uses z = x; custom auxiliary regressors cannot be passed) |
| `white_test` | heteroskedasticity.rs:64 | EXPOSED | Ex `ps.white_test` |
| `cooks_distance`, `dffits`, `influential_*` | influence.rs:11-101 | EXPOSED | Ex |
| `compute_leverage`, `high_leverage_points` | leverage.rs:111,185 | EXPOSED | Ex `ps.leverage`, `ps.high_leverage_points` |
| `partial_residuals` | partial_residuals.rs:66 | PARTIAL | `OLS`/`WLS` only |
| `partial_residuals_glm` | partial_residuals.rs:111 | MISSING | — |
| `added_variable` | partial_residuals.rs:255 | EXPOSED | `OLS`/`WLS.added_variable` |
| `check_binary_separation`, `check_count_sparsity`, `detect_separation` | quasi_separation.rs:87-395 | EXPOSED | Ex |
| `variance_inflation_factor`, `high_vif_predictors`, `generalized_vif` | vif.rs:41-206 | EXPOSED | Ex `ps.vif`, `ps.high_vif_predictors`, `ps.generalized_vif` |
| `generalized_vif_terms` (df, GVIF^(1/(2·Df))) | vif.rs:97,113 | PARTIAL | `ps.generalized_vif` lacks `df`/`adjusted_gvif`; fixture `issue196_gvif.rs` |
| `concordance` (C, Dxy, γ, τa) | accuracy.rs:117,161 | MISSING | `r_validation_accuracy.rs` |
| `somers2` | accuracy.rs:246 | MISSING | same |
| `rcorr_cens` | accuracy.rs:270,300 | MISSING | same |
| `brier_score`, `gini_md`, `nagelkerke_r2`, `effective_sample_size` | accuracy.rs:390-467 | MISSING | same |
| `r2_measures` | accuracy.rs:433,448 | MISSING | same |
| `lrm_stats` | accuracy.rs:475,541 | MISSING | same |
| `val_prob` | accuracy.rs:599,646 | MISSING | same |

### 2.8 inference

| Capability | Upstream | Status | Python name / gap |
|---|---|---|---|
| `anova_table` (Type I/II) | inference/anova_table.rs:97,249 | EXPOSED | Ex `ps.anova_table` (no `rank_tolerance`) |
| `nested_f_test` | nested_f.rs:99-251 | EXPOSED | Ex `ps.nested_f_test(n_reduced=)` |
| `nested_f_test_indices` | nested_f.rs:304 | PARTIAL | Only a reduced model made of the leading columns |
| Wald `anova` (anova.rms: chunk/nonlinear/interaction rows), `AnovaOptions` χ²/F | anova.rs:255-299 | MISSING | `r_validation_anova.rs` |
| `wald_test`, `wald_chunk`, `drop_intercept` | anova.rs:64-194 | MISSING | same |
| `approximate_model`, `approximation_path`, `heuristic_shrinkage`, `shrink_slopes` | approximation.rs:39-185 | MISSING | `r_validation_approximation.rs` |
| `lm_cluster_vcov` (multi-way, CR1/HC0/robcov) | cluster.rs:54,274 | EXPOSED | `OLS`/`WLS.cluster_vcov` |
| `glm_cluster_vcov` | cluster.rs:377 | MISSING | `r_validation_cluster.rs` |
| `cluster_sandwich` primitive | cluster.rs:176 | MISSING | low value |
| `CoefficientInference` | coefficient.rs:9-150 | EXPOSED (indirectly) | `*_summary` |
| `lr_test`, `model_lr_test` | likelihood.rs:81,94 | MISSING | `r_validation_likelihood.rs` |
| `fit_glm`, `glm_score_test`, `profile_confint` | likelihood.rs:416-531 | MISSING | same |
| `pool_rubin` (Barnard–Rubin df, fmi) | pool.rs:39,82 | MISSING | `r_validation_pool.rs` |
| `pooled_wald_d1` | pool.rs:175 | MISSING | same |
| `PredictWithSe` / `PredictSeOptions` | predict_se.rs:42-204 | EXPOSED | Py `.predict_se` (10 classes) |
| `compute_hc_*`, `HcType` | robust_covariance.rs:110-263 | EXPOSED | `hc_inference`, `hc_vcov`, `ols_summary(hc_type=)` |
| `fastbw` → `StepDown` | stepdown.rs:74,99 | MISSING | `r_validation_fastbw.rs` |
| `compute_variance_factor`, `compute_ridge_variance_factor`, `leverage_new` | variance_factor.rs:45-178 | EXPOSED | `.variance_factor()`, `.leverage_new()` |

### 2.9 design / effects / splines

| Capability | Upstream | Status | Fixture |
|---|---|---|---|
| `TermMap` (main/interaction terms) | design.rs:101-210 | MISSING | used by the anova/fastbw/effects tests |
| `Design` (combine bases, restricted interactions) | design.rs:212-315 | MISSING | — |
| `ModelSpec` builder (linear/rcs/lsp/categorical/interaction) | effects.rs:250-464 | MISSING | `r_validation_effects.rs` |
| `ModelSpec::row/contrast/double_contrast` | effects.rs:464-545 | MISSING | same |
| `ModelSpec::summary` (rms `summary` effects with Limits) | effects.rs:33,235,572 | MISSING | same |
| `predict_grid`, `predict_grid_simultaneous`, `simultaneous_critical` | effects.rs:627,868,1020 | MISSING | `r_validation_simultaneous.rs` |
| `nomogram` | effects.rs:673-750 | MISSING | `r_validation_nomogram.rs` |
| `Rcs` (`from_data`, norm, knots, basis, restate) | splines.rs:162,344-500 | MISSING | `r_validation_rcs.rs` |
| `rcs_default_knots(_with)`, `default_knot_quantiles` | splines.rs:175-213 | MISSING | same |
| `Lsp` | splines.rs:512-540 | MISSING | none |
| `restricted_interaction` | splines.rs:562 | MISSING | effects tests |
| `Basis` carrier | splines.rs:106-155 | MISSING | — |
| `BSpline` (knot placement, extrapolation, bias) | splines/bspline.rs:12-208 | MISSING | `issue309_bspline.rs` (sklearn) |

### 2.10 survival / validation / imputation / reduction / transform / utils

| Capability | Upstream | Status | Fixture |
|---|---|---|---|
| `kaplan_meier`, `survfit` (entry, weights, cluster, strata, conf types, NA/FH hazard, robust) | survival/mod.rs:81-453 | MISSING | `r_validation_survival.rs`, `r_validation_survfit_robust.rs` |
| `SurvCurve::median/restricted_mean/summary/survival_at` | survival/mod.rs:354-431 | MISSING | same |
| `survdiff` (log-rank, G-ρ, strata) | survival/mod.rs:772,802 | MISSING | `r_validation_survival.rs` |
| `coxph` (ties, entry, weights, offset, strata, ridge) | survival/cox.rs:58-531 | MISSING | `r_validation_cox.rs` |
| Cox `concordance`/`dxy`/`r2`/tests/lp | cox.rs:638-694 | MISSING | `issue208_cox_concordance.rs` |
| Cox residuals (score/martingale/deviance/schoenfeld/dfbeta(s)) + `robust_vcov` | cox.rs:700-868 | MISSING | `r_validation_coxdiag.rs` |
| `cox_zph`, `predict_survival` | cox.rs:433-1009 | MISSING | same |
| `Resamples` (bootstrap/CV/.632, seeded) | validation.rs:63-216 | MISSING | `r_validation_validate.rs` |
| `predab_resample(_par)` (closure fit/measure) | validation.rs:246-309 | MISSING | same; **closure API** |
| `validate_lrm`, `validate_ols` | validation.rs:431,515 | MISSING | same |
| `calibrate_lrm`, `calibrate_ols` | validation.rs:555-710 | MISSING | same |
| `calibrate_cph` | validation.rs:733,864 | MISSING | `r_validation_calibrate_cph.rs` |
| `bootcov(_par)` (closure fit) + percentile/linear-combination CI | validation.rs:946-1003 | MISSING | `r_validation_bootcov.rs`; **closure API** |
| `bootstrap_rows`, `cluster_bootstrap_rows`, `rank_intervals` | validation.rs:1045-1075 | MISSING | — |
| `areg_impute` (+ `AregImpute::complete`) | imputation.rs:25-171 | MISSING | `r_validation_aregimpute.rs` |
| `ImputeVariable`, `DonorMatch` | imputation.rs:38-51 | MISSING | same |
| `spearman2`(+categorical) | reduction.rs:36-131 | MISSING | `r_validation_reduction.rs` |
| `hoeffding_d` | reduction.rs:154,230 | MISSING | same |
| `hclust` | reduction.rs:290,374 | MISSING | same (tree output) |
| `varclus` | reduction.rs:529,555 | MISSING | same (tree output) |
| `redun` | reduction.rs:612-773 | MISSING | `r_validation_redun.rs` |
| `principal_components` | reduction.rs:864,903 | MISSING | `r_validation_pca.rs` |
| `cluster_scores` | reduction.rs:960 | MISSING | same |
| `transcan` | reduction.rs:995-1051 | MISSING | `r_validation_transcan.rs` |
| `box_cox_transform`, `box_cox_inverse` | transform.rs:37,51 | MISSING | `r_validation_transform.rs` |
| `box_cox` profile (λ̂, CI) | transform.rs:66-188 | MISSING | same |
| `smearing_estimate` (closure inverse) | transform.rs:282,298 | MISSING | same; **closure API** |
| `areg` (+ transform_y/predict/inverse_y/bootstrap) | transform/areg.rs:34-856 | MISSING | `r_validation_areg.rs` |
| `LM_ALIAS_TOLERANCE` | utils/matrix.rs:92 | EXPOSED | default `alias_tolerance` |
| `pretty`, `RRng` | utils/pretty.rs:8, utils/r_rng.rs:12 | MISSING | low priority |
| serde persistence of fitted models / `from_parts` | serde_impl.rs (feature `serde`); `from_parts` on many fitted types (0.12.0) | MISSING | `issue321_serde.rs` |

---

## 3. Hard-to-expose APIs and proposed designs

1. **`TermMap` / `ModelSpec` / `Design`** (Wald anova.rms, `wald_chunk`, `fastbw`, approximation, effects, contrasts, nomogram). These need a term structure, not a flat X.
   - **Proposal:** a small Python value object, `ps.Terms`. It is built from the formula layer (`python/polars_statistics/formula/` already expands `y ~ x1 + x2 + x1:x2`). New term constructors `rcs(x, k)`, `lsp(x, knots)`, `cat(x)` and `x %ia% z` record which output columns belong to each term and which are nonlinear.
   - Serialize it to kwargs (a list of `(name, cols, nonlinear_cols, interaction_of)`) and rebuild the `TermMap`/`ModelSpec` in Rust.
   - Expressions take `terms=` and return list-of-struct rows (`term`, `chi2`, `df`, `p`, ...). This matches the existing `ps.anova_table(terms=, term_names=)` convention, which already passes term groupings as kwargs.
2. **Closures** (`predab_resample`, `bootcov`, `smearing_estimate`). Don't expose the generic form. Use per-model wrappers that pick the fit closure in Rust:
   - `validate(model="ols"|"lrm"|"cph", ...)`
   - `bootcov(model="ols"|"logistic"|"ordinal"|"cox", ...)`
   - `smearing_estimate` only with the Box–Cox inverse, or `log`.
3. **Variable-length outputs** (KM curves, survdiff tables, paths, CV curves, hclust/varclus trees, nomogram axes). Return `List(Struct)` fields within the per-group struct, the same way `ps.augment` returns per-row lists. For trees, a merge matrix (`merge_left`, `merge_right`, `height`), as R's `hclust` does, keeps it tabular. Return the nomogram as axis tables only; no plotting.
4. **Multi-dataset outputs** (`areg_impute`, `transcan` imputations). The m completed datasets don't fit a grouped expression. Use a PyModel `AregImpute(...).fit(df)` with `.complete(k) -> pl.DataFrame`, plus `ps.pool_rubin` (expression or function) over m stored fits.
5. **`na_action` exclude padding** works against the expression semantics. Expressions already pad output to the group length via `null_policy`. Expose `na_action` on the PyModels only (`omit`/`exclude`/`fail`) and leave the expression `null_policy` as it is.
6. **Persistence.** Enable the upstream `serde` feature and implement `__getstate__`/`__setstate__` per PyModel by serializing the fitted object (bincode or JSON bytes). The 40+ classes are mechanical once a macro exists.
7. **Multi-class / multi-intercept outputs** (multinomial coefficient matrix, ordinal intercepts). Use the existing list/array struct fields (a `List(List(f64))` coefficient matrix plus a `classes` field), as the GLMM factor matrices do today.

---

## 4. Families of MISSING/PARTIAL work, with estimates

Effort scale: S ≈ under 1 phase-day, M ≈ 1 phase, L ≈ 2 phases, XL ≈ 3+ phases. "Fns" means new Python entry points: expressions plus classes, counting `_summary`/`_predict` variants.

| # | Family | Missing/partial capabilities | New Python surface (est.) | API shape (following conventions) | Output schema sketch | R fixtures upstream | Depends on | Effort |
|---|---|---|---|---|---|---|---|---|
| F1 | **Small options & accessors on existing models** (the long tail) | ~40 rows: GLM `vcov`; binomial weights; offset on binomial/gamma/tweedie; `error_on_non_convergence`; NB theta controls; Gamma link_power + `ps.gamma*` expressions; Tweedie expression link_power; residual accessors for Probit/Cloglog/NB/Tweedie; `IterativeFit` on Huber/Quantile/BR/ARD/ALM/TheilSen; ALM `vcov`/t/CI; Ridge `vcov`; WLS getters + `solve_method`; Ridge/EN `lambda_scaling`; EN `n_nonzero`; BLS vector bounds; Isotonic weights/tol; Huber weights; LARS `coefs_path`/`active`; BR/ARD `sigma`/`log_marginal_likelihood`/`kept_features`; PLS loadings/scores; PSpline knots/cov/`mean_se`; LmDynamic `auto_span`/span; Aid `anomaly_alpha`; RLS `update`/`p_matrix`; GLMM AIC/BIC/residuals/fitted/RE CIs/`n_agq`; PenalizedGLM/AFT expression `vcov_type`; PenalizedGLM `augment`/`predict_se`; AFT residuals and vector survival curves; GVIF terms; BKW; `press` on GLMs; `nested_f_test_indices`; `anova_table(rank_tolerance)`; `breusch_pagan` z | ~10 new expressions (`gamma`, `gamma_summary`, `gamma_predict`, …) plus ~60 getters/kwargs | Add getters and kwargs to the existing Py classes and expression kwargs. No new schema except `ps.gamma*`, which mirrors `ps.poisson*` | reuse `glm_output_dtype` etc.; GVIF adds `df`, `adjusted_gvif` | `r_validation_glm_vcov`, `issue308_glm_weights`, `r_validation_glmm_nagq`, `r_validation_augment_penalized_glm`, `r_validation_predict_se`, `issue196_gvif`, `issue207_bkw`, `r_validation_lars_path`, `r_validation_pls`, `r_validation_pspline`, `r_validation_bayesian`, `issue201_alm_vcov` | none | L (best split into 2 phases: GLM-side and linear-side) |
| F2 | **Quantile inference** | `inference(QuantileSe)`, `predict_interval`, `quantile_process`, `hall_sheather_bandwidth` | 2 expressions (`quantile_summary(se="nid"\|"iid"\|"boot")`, `quantile_predict(interval=)`) + 2 Py methods | Expression + PyModel method, like `ols_summary` | coefficient table struct {term, estimate, se, t, p, ci_lo, ci_hi} | `r_validation_quantile_inference.rs`, `r_validation_quantile_predict_interval.rs` | — | S |
| F3 | **Accuracy indexes** | concordance, somers2, rcorr_cens, brier, gini_md, nagelkerke_r2, effective_sample_size, r2_measures, lrm_stats, val_prob | ~8 expressions | Pure `(y, pred[, w])` aggregations, like the existing `ps.*` stat tests | flat structs, e.g. {c, dxy, gamma, tau_a, n}; `val_prob` → {dxy, c, r2, d, u, q, brier, intercept, slope, emax, e90, eavg, …} | `r_validation_accuracy.rs` + `generate_accuracy_validation.R` | — (Cox concordance in F6 reuses it) | S–M |
| F4 | **Inference add-ons without TermMap** | `glm_cluster_vcov` (all GLMs, PenalizedGLM, AFT); `lr_test`/`model_lr_test`; `glm_score_test`; `profile_confint`; `wald_test(C, r)` with a contrast matrix | 4–5 expressions + `cluster_vcov()` on ~9 Py classes | Py `.cluster_vcov(clusters, type=)` (copy OLS); expression `ps.lr_test(y, x_full, x_reduced, family=)` | {statistic, df, p_value} | `r_validation_cluster.rs`, `r_validation_likelihood.rs`, `r_validation_anova.rs` | F1 (GLM `vcov`) | M |
| F5 | **Regularisation paths & CV** | `fit_path`, `cv_path`, `lambda_grid`, Ridge/EN `path`/`cv_path`, cv.rs fold generators, time-series splits, `cv_path_splits`, nested CV, `lowess`/`lowess_smooth` | ~6 expressions (`ridge_path`, `elastic_net_path`, `cv_path`, `cv_folds`, `lowess`, `lowess_smooth`) + `path()` on Py Ridge/ElasticNet | Path → one row per λ as `List(Struct{lambda, df, dev_ratio, coefs})`; CV → {lambda_min, lambda_1se, cvm, cvsd}; folds → per-row fold-id expression (map_batches, like the `*_residuals` expressions) | as described | `r_validation_reg_path.rs`, `r_validation_cv_mae.rs`, `r_validation_lowess.rs`, `issue204_lowess_smooth.rs`; folds: sklearn only | — | M |
| F6 | **Survival: KM, survfit, survdiff, Cox** | 7 rows plus `calibrate_cph` (F9) | ~8: `ps.kaplan_meier`/`survfit`, `ps.survdiff` (log-rank), `ps.coxph`, `ps.coxph_summary`, `ps.coxph_predict`, `ps.cox_zph` expressions + Py `Cox` class (residuals, zph, predict_survival, robust vcov) | Expression + PyModel, like AFT today | KM: `List(Struct{time, n_risk, n_event, surv, se, lower, upper})` + {median, rmean}; survdiff: {chisq, df, p, observed[], expected[]}; Cox: GLM-like coefficient struct + {concordance, dxy, r2, lr/wald/score tests} | `r_validation_survival.rs`, `r_validation_survfit_robust.rs`, `r_validation_cox.rs`, `r_validation_coxdiag.rs`, `issue208_cox_concordance.rs` | F3 (concordance) optional | L |
| F7 | **Ordinal / continuation ratio / multinomial** | ordinal (6 rows), CR (3), multinomial (2), PO score test | ~9: `ps.ordinal`/`_summary`/`_predict` (probs, mean, quantile) + Py `Ordinal`; `ps.continuation_ratio` + Py; `ps.multinomial_logistic`/`_predict` + Py | Expression + PyModel (logistic pattern) | Ordinal: {intercepts[], levels[], coefficients[], se, z, p, lr_chisq, aic, …}; multinomial: {classes[], coefficient matrix `List(List)`, intercepts[]} | `r_validation_ordinal*.rs`, `r_validation_quantile_orm.rs`, `r_validation_po_diagnostics.rs`, `r_validation_continuation_ratio.rs`; multinomial: sklearn only | F4 (cluster vcov pattern) optional | L |
| F8 | **GLS** | builder (9 correlation structures × 4 variance functions × REML/ML) + fitted | 3–4: `ps.gls`/`_summary`/`_predict` + Py `GLS` | PyModel first; the expression needs `group=` and `time=` columns (correlation is within subject). This works as a grouped expression with extra key columns, like the GLMM PyModel `fit(groups=)` | GLM-like coefficient struct + {sigma, loglik, aic, bic, corr_params[], var_params[]} | `r_validation_gls.rs`, `r_validation_gls_210.rs` | — | M–L |
| F9 | **rms validation: validate / calibrate / bootcov** | Resamples, validate_lrm/ols, calibrate_lrm/ols/cph, bootcov, bootstrap_rows | ~5: `ps.validate(model=)`, `ps.calibrate(model=)`, `ps.bootcov(model=)` expressions + Py methods `.validate()/.calibrate()/.bootcov()` on OLS/Logistic(/Cox) | Per-model wrappers instead of closures (§3.2), with seed kwargs as in `resampling.py` | validate → `List(Struct{index, apparent, train, test, optimism, corrected, n})`; calibrate → `List(Struct{predicted, actual, corrected})` + {mean_abs_err, …}; bootcov → {vcov, se, ci} | `r_validation_validate.rs`, `r_validation_calibrate_cph.rs`, `r_validation_bootcov.rs` (R RNG replay via `RRng`) | F6 for cph; F3 for indexes | M–L |
| F10 | **Splines & term structures** (the rms foundation) | Rcs, Lsp, BSpline, default knots, restricted_interaction, Basis, Design, TermMap, ModelSpec | ~5 expressions (`ps.rcs(x, k)`, `ps.lsp`, `ps.bspline` basis expressions returning a struct of columns) + formula terms `rcs()`/`lsp()`/`bs()` + `ps.Terms` value object | Basis expressions follow the `map_batches` pattern; formula integration in `python/polars_statistics/formula/` | basis → `Struct{x, x', x'', …}` (unnest-able) + knots metadata | `r_validation_rcs.rs`; BSpline: sklearn | — | M |
| F11 | **Wald anova.rms / fastbw / approximation / effects / contrasts / nomogram / simultaneous** | anova, wald_chunk, fastbw, approximate_model/path, shrinkage, ModelSpec summary/contrast/predict_grid, simultaneous CIs, nomogram | ~7: `ps.anova_rms`, `ps.fastbw`, `ps.approximate`, `ps.effects_summary`, `ps.contrast`, `ps.predict_grid`, `ps.nomogram` | Take `terms=` (from F10) plus a fitted model kind; return list-of-struct tables | anova → `List(Struct{term, chi2/F, df, p, kind})`; fastbw → {deleted[], kept[], aic path}; effects → `List(Struct{term, low, high, diff, effect, se, lo, hi})` | `r_validation_anova.rs`, `r_validation_fastbw.rs`, `r_validation_approximation.rs`, `r_validation_effects.rs`, `r_validation_simultaneous.rs`, `r_validation_nomogram.rs` | **F10** (hard); F7/F6 for ordinal/Cox models | XL |
| F12 | **Penalization: pentrace / penalized OLS** | PenaltySpec, penalty matrices, pentrace (ordinal), penalized_ols, pentrace_ols, effective_df_by_term | 3: `ps.penalized_ols`, `ps.pentrace(model=)` + Py method | Expression with a `penalty=` grid; per-term penalties need `terms=` | pentrace → `List(Struct{penalty, df, aic, bic, aic_c})` + best | `r_validation_pentrace.rs`, `r_validation_ordinal_penalty.rs` | F10; F7 (ordinal) | M |
| F13 | **Imputation + pooling** | areg_impute, complete, pool_rubin, pooled_wald_d1, transcan imputations | 3–4: Py `AregImpute` (+ `.complete(k)`), `ps.pool_rubin` (function over m fits), `pooled_wald` | PyModel/DataFrame-level, not a grouped expression (§3.4) | pool → {estimate[], se[], df[], fmi[], riv[]} | `r_validation_aregimpute.rs`, `r_validation_pool.rs` | F10 (`nk` splines are internal, so a soft dependency) | M |
| F14 | **Reduction: spearman2 / hoeffding / varclus / hclust / redun / PCA / transcan** | 8 rows | ~7 expressions | Multi-column aggregations, like the correlation expressions; trees as a merge matrix | spearman2 → {rho2, f, df1, df2, p, adj_rho2}; varclus/hclust → `List(Struct{merge_l, merge_r, height})` + labels; pca → {sdev[], loadings, prop_var[]} | `r_validation_reduction.rs`, `r_validation_redun.rs`, `r_validation_pca.rs`, `r_validation_transcan.rs` | — | M |
| F15 | **Transforms: Box–Cox / smearing / areg** | 4 rows | 3–4: `ps.box_cox` (profile), `ps.box_cox_transform`/`inverse`, `ps.areg` (+ Py `Areg` for predict/inverse) | Expression; smearing fixed to Box–Cox/log inverses | box_cox → {lambda, ci_lo, ci_hi, profile `List(Struct{lambda, loglik})`} | `r_validation_transform.rs`, `r_validation_areg.rs` | — | S–M |
| F16 | **Mediation** | `mediate` + options | 1–2: `ps.mediate(y, m, x, covariates, method=, n_sims=, seed=)` | Expression (grouped) | {acme, ade, total, prop_mediated} × {estimate, lo, hi, p} | `r_validation_mediation.rs` | — | S–M |
| F17 | **`na_action` (omit/exclude/fail)** | NaAction on OLS/WLS/Ridge/EN/GLMs | kwargs on ~12 Py classes | PyModel only (§3.5) | — | `issue176_na_action.rs`, `issue205_na_exclude.rs`, `generate_na_exclude_validation.R` | — | S–M |
| F18 | **Persistence (serde / pickle)** | serde feature, `from_parts` | `__getstate__`/`__setstate__` on ~40 classes | macro in `src/pymodels/` | bytes | `issue321_serde.rs` (round-trip, not R) | none (better after the new classes from F6–F8 exist) | M |
| F19 | **Online / streaming extras** | `SufficientStats` (push/merge/to_bytes), `fit_from_state/moments`, RLS `update` | Py `SufficientStats` + 3 methods | Mirror `MomentAccumulator` | — | `issue122_sufficient_stats.rs` (no R) | — | S |
| F20 | **Aid heuristic / misc utils** | `compute_aid*`, `AidOptions`, `to_alm_distribution`, `pretty`, `RRng` | 1–2 | expression | as `ps.aid` | `aid_heuristic_parity.rs` (DuckDB) | — | S (low value) |

**Dependency graph (main edges):** F10 → F11, F12, F13 (soft). F6 → F9 (cph). F3 → F6 (concordance) and F9 (indexes). F1 (GLM `vcov`) → F4. F7 → F12 (pentrace is ordinal-based). F18 is best done last so that it covers the new classes.

**Rough total:** ~95–110 new Python entry points (expressions and classes) plus ~60 getters/kwargs. That is about 25–30 phase-equivalents, or 3–4 milestones.

---

## 5. Recommended milestone ordering

**Milestone A: "Complete the existing models"** (quick, R-validated wins, low design risk)
1. F1a: GLM-side tail (`vcov`, weights, offset, `ps.gamma*`, residual accessors, GLMM AIC/BIC/residuals/`n_agq`, PenalizedGLM `augment`/`predict_se`, `vcov_type` passthrough, AFT residuals/vector curves).
2. F1b: linear-side tail (Ridge `vcov`, WLS getters, LARS path, PLS loadings, PSpline, Bayesian, ALM `vcov`, `IterativeFit`, BLS vector bounds, isotonic weights, GVIF terms, BKW).
3. F2: quantile inference.
4. F17: `na_action` on the PyModels.
5. F4: GLM cluster vcov + LR/score tests.

**Milestone B: "New model families"**
6. F3: accuracy indexes (small, and it unblocks F6 and F9).
7. F6: survival (KM, survdiff, Cox).
8. F7: ordinal / CR / multinomial.
9. F8: GLS.
10. F16: mediation.

**Milestone C: "rms toolkit"**
11. F10: splines + `ps.Terms` + formula `rcs()`/`lsp()`. This is the foundation and needs a design spike first; the formula integration is the riskiest part.
12. F11: Wald anova.rms, fastbw, approximation, effects/contrasts, simultaneous, nomogram.
13. F9: validate / calibrate / bootcov (OLS, logistic, then cph).
14. F12: pentrace / penalized OLS.
15. F15: Box–Cox / areg.

**Milestone D: "Data-prep, paths and plumbing"**
16. F5: regularisation paths, CV and lowess.
17. F14: reduction (spearman2, varclus, redun, PCA, transcan).
18. F13: aregImpute + Rubin pooling.
19. F18: pickle persistence across all classes, done last so it covers every new class.
20. F19 / F20: streaming `SufficientStats`, Aid heuristic (optional).

**Rationale.**
- A has no design risk and closes most of the PARTIAL rows.
- B adds the most user-visible models; each one stands alone and has strong R fixtures.
- C must start with the `Terms`/formula design, because F11 and F12 rest on it.
- D items are independent of each other and can be reordered or dropped.
- Persistence goes last so it is written once for the final set of classes.
