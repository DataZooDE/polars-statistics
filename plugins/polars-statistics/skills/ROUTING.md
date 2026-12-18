# polars-statistics Skill Routing

This document maps representative user task-prompts to the correct polars-statistics skill.
Use it to verify that skill `description` fields route correctly and to calibrate future
description edits.

---

## Skill Descriptions (source of truth)

| Skill | `description` |
|-------|---------------|
| `polars-statistics-getting-started` | Get started with polars-statistics — install the package, understand the two API styles (expressions vs. PyModel classes), choose the right model with the decision matrix, and migrate from sklearn. |
| `polars-statistics-hypothesis-tests` | Use polars-statistics hypothesis tests — run one-sample / two-sample / paired t-tests, Mann-Whitney, Kruskal-Wallis, normality tests, correlation tests, chi-square, Fisher's exact, TOST equivalence tests, two-sample KS / Anderson-Darling k-sample / Cramér-von Mises / Epps-Singleton distribution tests, MMD (several kernels, univariate or multivariate), energy distance, Wasserstein distance and its permutation test, effect sizes (Cohen's d, rank-biserial), Jarque-Bera normality, ACF/PACF, Ljung-Box/Box-Pierce and Durbin-Watson autocorrelation tests, Kaplan-Meier survival curves and the log-rank test, IID or block (stationary/circular/moving-block) bootstrap confidence intervals, Diebold-Mariano / SPA / Model Confidence Set forecast comparison, or model evaluation (ROC / PR / calibration curves, AUC with its random-classifier p-value, Brier, log-loss, confusion matrix and classification / regression / ranking metric suites, Harrell's concordance, rcorr.cens, lrm stats and val.prob), or data drift monitoring (PSI, Kullback-Leibler, Jensen-Shannon, Hellinger, TVD / z / chi-squared / G drift tests, evidently-style column_drift, dataset_drift and drift_report), or model monitoring against a fitted reference (isotonic / Platt score calibration, PCA, NannyML-style reconstruction drift, threshold bands, CBPE performance estimation without labels, embedding drift) as Polars expressions. |
| `polars-statistics-anova` | Use polars-statistics ANOVA — run one-way ANOVA (Fisher or Welch), two-way ANOVA, repeated-measures ANOVA with Greenhouse-Geisser / Huynh-Feldt sphericity corrections, or intraclass correlation coefficient (ICC); follow up with post-hoc pairwise comparisons (Tukey HSD, pairwise t-tests with confidence intervals, Dunn's test) and p-value adjustment (p_adjust, including R's n = total number of hypotheses) as Polars expressions. |
| `polars-statistics-regression` | Use polars-statistics regression — fit OLS, Ridge, Lasso, Elastic Net, WLS, RLS, BLS, NNLS, Quantile, Huber, PLS, ALM, or any GLM (logistic, Poisson, Negative Binomial, Tweedie, Probit, Cloglog, penalized GLM with priors and offsets), AFT survival regression with censoring, Cox proportional hazards (coxph, cox_zph, CoxPH with residuals and survfit curves), ordinal regression (proportional odds / cumulative link rms::orm and MASS::polr, continuation-ratio), multinomial logistic regression, GLS for longitudinal data (nlme::gls AR(1)/compound-symmetry/unstructured correlation), causal mediation analysis (mediate: ACME/ADE), or GLMM mixed models (including Negative Binomial/Gamma/Tweedie families with an offset), as Polars expressions or as PyModel classes; use R-style formulas with interactions, polynomial and regression-spline terms (rms rcs/lsp, B-splines) and the Terms term structure, rms anova Wald chunk tests per term (wald_anova), fastbw backward step-down, summary.rms effects, contrast.rms, Predict curves and nomograms, rms penalized ols / lrm with pentrace, and validate / calibrate / calibrate.cph / bootcov resampling validation; Box-Cox profile, smearing back-transformation and areg optimal transformations; get standard errors and p-values for Huber/RANSAC robust fits and GLMM fixed effects, or leverage/variance diagnostics for OLS/WLS/Ridge; get broom::augment-style per-observation diagnostics (augment) for any supported model, a model_info summary of what was fit, or empirical-Bayes shrinkage (eb_shrink) of noisy per-group estimates; get prediction standard errors (predict_se, se=True), robust HC and one/multi-way cluster covariance, nested F tests and Type I/II ANOVA tables, Breusch-Pagan/White heteroskedasticity tests, exact logistic separation detection, leave-one-out fits and PRESS, and partial-residual/added-variable diagnostics; GLM likelihood-ratio/score/Wald tests and profile-likelihood CIs, quantile-regression inference (nid/iid/boot SEs, rq process), na_action missing-value handling and variance-decomposition collinearity diagnostics. |
| `polars-statistics-results` | Consume polars-statistics expression results — extract struct fields, unnest result columns, call to_dict() and summary() on PyModel classes, handle PyRuntimeError for unfitted models, or work with the typed .pyi API. |

---

## Routing Map

### Family: Getting Started

| Prompt | Routes to | Verdict |
|--------|-----------|---------|
| "How do I install polars-statistics?" | `polars-statistics-getting-started` | CORRECT — "install the package" is explicit in description |
| "What's the difference between the expression API and PyModel classes?" | `polars-statistics-getting-started` | CORRECT — "understand the two API styles" matches exactly |
| "Which model should I use for my problem?" | `polars-statistics-getting-started` | CORRECT — "choose the right model with the decision matrix" |
| "How do I migrate from sklearn Ridge to polars-statistics?" | `polars-statistics-getting-started` | CORRECT — "migrate from sklearn" explicit in description |
| "Which model for time-to-event data with censoring?" | `polars-statistics-getting-started` | CORRECT — "choose the right model with the decision matrix" explicit; the Model Selection Matrix routes survival/censoring rows to `AFT`/`ps.aft` |
| "Which test should I use to check my regression residuals for autocorrelation or heteroskedasticity?" | `polars-statistics-getting-started` | CORRECT — "choose the right model with the decision matrix"; the 0.10.0 Model Selection Matrix rows point to `ps.ljung_box` / `ps.durbin_watson_test` (hypothesis-tests) and `ps.breusch_pagan` (regression) |
| "What changed in polars-statistics 0.10.0 and which polars versions are supported?" | `polars-statistics-getting-started` | CORRECT — "install the package" covers requirements; the "Version notes (0.10.0)" section lists `polars>=1.10,<3`, the engine upgrades and the PyModel NaN-row change |
| "My cohen_kappa statistic changed after upgrading to 0.11 — what changed?" | `polars-statistics-getting-started` | CORRECT — the "Version notes (0.11.0)" section lists the additive output fields and the association-measure `statistic` → z change; details in hypothesis-tests |
| "What's new in polars-statistics 0.14.0?" | `polars-statistics-getting-started` | CORRECT — "install the package" covers versions; the "Version notes (0.14.0)" section lists the evaluation functions and the ordinal / multinomial / GLS / mediation families |
| "Which model for an ordered outcome, or for repeated measures per patient?" | `polars-statistics-getting-started` | CORRECT — "choose the right model with the decision matrix"; 0.14.0 rows point to `ps.ordinal` / `ps.continuation_ratio`, `ps.multinomial_logistic`, `ps.gls` and `ps.mediate` |
| "How do I check how good my classifier is?" | `polars-statistics-getting-started` | CORRECT — "choose the right model with the decision matrix"; 0.14.0 evaluation rows point to `ps.auc`, `ps.roc_curve`, `ps.calibration_curve`, `ps.classification_metrics` (hypothesis-tests) |

### Family: Hypothesis Tests

| Prompt | Routes to | Verdict |
|--------|-----------|---------|
| "Run an independent t-test between two groups" | `polars-statistics-hypothesis-tests` | CORRECT — "t-tests" explicit in description |
| "Test if two samples are significantly different (nonparametric, two-sample)" | `polars-statistics-hypothesis-tests` | CORRECT — "Mann-Whitney" / nonparametric tests described |
| "Check if my data is normally distributed" | `polars-statistics-hypothesis-tests` | CORRECT — "normality tests" explicit |
| "Compute Pearson correlation with a confidence interval" | `polars-statistics-hypothesis-tests` | CORRECT — "correlation tests" explicit |
| "Fisher's exact test on a 2x2 contingency table" | `polars-statistics-hypothesis-tests` | CORRECT — "Fisher's exact" explicit |
| "Are these two samples equivalent? (TOST)" | `polars-statistics-hypothesis-tests` | CORRECT — "TOST equivalence tests" explicit |
| "Compare distribution shapes with MMD or energy distance" | `polars-statistics-hypothesis-tests` | CORRECT — "MMD, energy distance" explicit |
| "Compute Cohen's d between two groups" | `polars-statistics-hypothesis-tests` | CORRECT — "effect sizes (Cohen's d...)" explicit |
| "Rank-biserial effect size for a Mann-Whitney test" | `polars-statistics-hypothesis-tests` | CORRECT — "rank-biserial" explicit |
| "Jarque-Bera normality test" | `polars-statistics-hypothesis-tests` | CORRECT — "Jarque-Bera normality" explicit |
| "Bootstrap confidence interval for the mean of a time series" | `polars-statistics-hypothesis-tests` | CORRECT — "bootstrap confidence intervals" explicit; `block_length` handles the time-series/dependent-data case |
| "Conditional (R fisher.test) odds ratio" | `polars-statistics-hypothesis-tests` | CORRECT — "Fisher's exact" family; `fisher_exact_conditional` documented in the API reference |
| "Hodges-Lehmann confidence interval for a Mann-Whitney test in group_by" | `polars-statistics-hypothesis-tests` | CORRECT — "Mann-Whitney" explicit; `conf_level` / Hodges-Lehmann `estimate`/`ci_lower`/`ci_upper` documented in the API reference |
| "One-sample t-test: is the mean fill weight different from 500 g?" | `polars-statistics-hypothesis-tests` | CORRECT — "one-sample / two-sample / paired t-tests" explicit; `ttest_1samp` (0.10.0) |
| "Two-sample Kolmogorov-Smirnov test between control and treatment" | `polars-statistics-hypothesis-tests` | CORRECT — "two-sample KS" explicit; `ks_test_2sample` |
| "Do these three production batches come from the same distribution? (Anderson-Darling k-sample)" | `polars-statistics-hypothesis-tests` | CORRECT — "Anderson-Darling k-sample" explicit; `ad_test_ksamp` |
| "Cramér-von Mises or Epps-Singleton test of two distributions" | `polars-statistics-hypothesis-tests` | CORRECT — "Cramér-von Mises / Epps-Singleton distribution tests" explicit |
| "Plot the ACF and PACF of my daily sales series" | `polars-statistics-hypothesis-tests` | CORRECT — "ACF/PACF" explicit; `ps.acf` / `ps.pacf` return the values (no plotting) |
| "Ljung-Box test on the residuals of my ARIMA model with fitdf=2" | `polars-statistics-hypothesis-tests` | CORRECT — "Ljung-Box/Box-Pierce" explicit; `ljung_box(x, lag, fitdf)` |
| "Durbin-Watson test for autocorrelated OLS residuals" | `polars-statistics-hypothesis-tests` | CORRECT — "Durbin-Watson" explicit (regression does not name it); `durbin_watson_test(residuals, *x)` takes the residuals plus the regressors |
| "Moving-block bootstrap confidence interval for the median of a time series" | `polars-statistics-hypothesis-tests` | CORRECT — "block (stationary/circular/moving-block) bootstrap confidence intervals" explicit; `bootstrap_ci(..., method="moving_block", block_length=)` |
| "ROC curve and AUC of my churn classifier per model version" | `polars-statistics-hypothesis-tests` | CORRECT — "ROC / PR / calibration curves, AUC" explicit; `ps.roc_curve` / `ps.auc` in `group_by("version").agg(...)` (0.14.0) |
| "Is my classifier's AUC better than random? Give me a p-value" | `polars-statistics-hypothesis-tests` | CORRECT — "AUC with its random-classifier p-value" explicit; `ps.auc(...)["p_value"]`, `ps.auc_null_p_value` |
| "Has the distribution of my model inputs drifted since training? (PSI / evidently-style drift report)" | `polars-statistics-hypothesis-tests` | CORRECT — "data drift monitoring (PSI ... column_drift, dataset_drift and drift_report)" explicit; `ps.drift_report(ref_df, cur_df)` then `ps.dataset_drift("drifted")` (0.14.0) |
| "Population stability index of a credit score per month with decile bins" | `polars-statistics-hypothesis-tests` | CORRECT — "PSI" explicit; `ps.psi("score", is_reference=..., binning="quantile", n_bins=10)` in `group_by("month")` (0.14.0) |
| "Jensen-Shannon or Hellinger distance between the category mix of two periods" | `polars-statistics-hypothesis-tests` | CORRECT — "Jensen-Shannon, Hellinger" explicit; label (String) columns are counted per category (0.14.0) |
| "Estimate my classifier's ROC AUC on this week's data before the labels arrive (NannyML CBPE)" | `polars-statistics-hypothesis-tests` | CORRECT — "CBPE performance estimation without labels" explicit; `cbpe = ps.CBPE().fit(ref_scores, ref_labels)` then `group_by("chunk").agg(ps.cbpe_estimate("score", model=cbpe))` (0.14.0) |
| "Multivariate drift of my features via PCA reconstruction error per chunk, with alert thresholds" | `polars-statistics-hypothesis-tests` | CORRECT — "NannyML-style reconstruction drift, threshold bands" explicit; `ps.ReconstructionDrift().fit(ref)`, `ps.reconstruction_error(cols, model=drift)`, `drift.thresholds(...)` / `ps.threshold_alert` (0.14.0) |
| "Has the distribution of my text embeddings drifted? (MMD / mean-embedding distance)" | `polars-statistics-hypothesis-tests` | CORRECT — "embedding drift" explicit; `ps.embedding_mmd_drift("emb", is_reference=...)`, `ps.embedding_distance_drift(..., threshold="bootstrap")` (0.14.0) |
| "Calibrate classifier scores with isotonic regression or Platt scaling and apply the calibrator per segment" | `polars-statistics-hypothesis-tests` | CORRECT — "isotonic / Platt score calibration" explicit; `ps.IsotonicCalibrator().fit(s, y)` then `ps.calibrate("score", model=cal)`; the `Isotonic` regression class (regression skill) fits x→y curves, not score calibration (0.14.0) |
| "Precision, recall, F1 and MCC per month for a multiclass model (macro average)" | `polars-statistics-hypothesis-tests` | CORRECT — "classification metric suites" explicit; `ps.classification_metrics(average="macro")` |
| "Is my predicted probability well calibrated? Brier score and reliability diagram" | `polars-statistics-hypothesis-tests` | CORRECT — "calibration curves, Brier" explicit; `ps.calibration_curve`, `ps.brier_score`, `ps.val_prob` |
| "NDCG@10 and MAP of my recommender across users" | `polars-statistics-hypothesis-tests` | CORRECT — "ranking metric suites" explicit; `ps.ranking_metrics(query, relevance, score, k=10)` |
| "MAE, RMSE, MAPE and R² of a forecast per store" | `polars-statistics-hypothesis-tests` | CORRECT — "regression metric suites" explicit; `ps.regression_metrics` (point-forecast accuracy; a DM test comparing two forecasts is `ps.diebold_mariano`) |
| "Harrell's C index / Somers' Dxy of my risk score; external validation like rms val.prob" | `polars-statistics-hypothesis-tests` | CORRECT — "Harrell's concordance, rcorr.cens, lrm stats and val.prob" explicit; `ps.concordance`, `ps.rcorr_cens` (censored), `ps.val_prob` |
| "Log-loss of my predicted probabilities per week" | `polars-statistics-hypothesis-tests` | CORRECT — "log-loss" explicit; `ps.log_loss("y", "p", pos_label=)` (0.14.0) |
| "Precision-recall curve for an imbalanced fraud model" | `polars-statistics-hypothesis-tests` | CORRECT — "ROC / PR / calibration curves" explicit; `ps.pr_curve`, parallel lists `thresholds`, `precision`, `recall` (0.14.0) |
| "Confusion matrix of predicted vs. true species labels" | `polars-statistics-hypothesis-tests` | CORRECT — "confusion matrix" explicit; `ps.confusion_matrix` returns `labels` and `counts` (0.14.0) |
| "AUC threshold above which a drift domain classifier signals drift" | `polars-statistics-hypothesis-tests` | CORRECT — "AUC with its random-classifier p-value" explicit; `ps.auc_null_quantile(n_pos, n_neg, prob=0.95)` (0.14.0) |
| "Weighted AUC / somers2 with case weights" | `polars-statistics-hypothesis-tests` | CORRECT — "AUC" explicit; `ps.auc(..., weights=)` is `Hmisc::somers2` (p_value NaN) — there is no `somers2` function (0.14.0) |
| "NDCG@5 for one ranked list" | `polars-statistics-hypothesis-tests` | CORRECT — "ranking metric suites" explicit; `ps.ndcg_at_k(relevance, score, k=5)` (0.14.0) |
| "Print rms::lrm statistics (LR chi², R², g, Brier) from my logistic model's linear predictor" | `polars-statistics-hypothesis-tests` | CORRECT — "lrm stats" explicit; `ps.lrm_stats(y, lp, df)` (0.14.0); fit the model with `ps.logistic` in regression |
| "Gini mean difference / g-index, effective sample size, Nagelkerke R²" | `polars-statistics-hypothesis-tests` | CORRECT — "Harrell's concordance ... lrm stats" family; `ps.gini_md`, `ps.effective_sample_size`, `ps.nagelkerke_r2`, `ps.r2_measures` (0.14.0) |
| "Partial AUC up to FPR 0.1" | `polars-statistics-hypothesis-tests` | CORRECT — "AUC" explicit; the skill states partial AUC is not available in 0.14.0 (integrate `ps.roc_curve` yourself) |
| "Isotonic / Platt calibration of my classifier's probabilities" | `polars-statistics-hypothesis-tests` | CORRECT — "isotonic / Platt score calibration" explicit; `IsotonicCalibrator` / `PlattCalibrator` with `ps.calibrate` (0.14.0) |
| "Which forecasting models belong to the Model Confidence Set?" | `polars-statistics-hypothesis-tests` | CORRECT — "SPA / Model Confidence Set forecast comparison" explicit; `model_confidence_set` with `bootstrap_method`, `mcs_p_values`, `elimination_order` |
| "Why did my SPA p-values change after upgrading to 0.10?" | `polars-statistics-hypothesis-tests` | CORRECT — "SPA" explicit; the gotcha explains that `p_value_consistent` / `p_value_upper` were swapped before 0.10 |
| "MMD two-sample test with a fixed Gaussian bandwidth" | `polars-statistics-hypothesis-tests` | CORRECT — "MMD" explicit; `mmd_test(..., bandwidth=)` |
| "Kaplan-Meier survival curve per treatment arm with 95% CIs" | `polars-statistics-hypothesis-tests` | CORRECT — "Kaplan-Meier survival curves" explicit; `kaplan_meier(time, event, conf_type=)` in `group_by("arm")` (0.11.0) |
| "Log-rank test: does survival differ between the three groups?" | `polars-statistics-hypothesis-tests` | CORRECT — "the log-rank test" explicit; `log_rank(time, event, group)` (0.11.0). Covariate-adjusted survival (AFT) stays with `polars-statistics-regression` |
| "Wasserstein distance between last month's and this month's score distribution, with a p-value" | `polars-statistics-hypothesis-tests` | CORRECT — "Wasserstein distance and its permutation test" explicit; `wasserstein_test(x, y, p=1, n_permutations=, seed=)` returns `distance`, `distance_normed`, `p_value` (0.11.0) |
| "Multivariate MMD test on three feature columns of two datasets" | `polars-statistics-hypothesis-tests` | CORRECT — "MMD (several kernels, univariate or multivariate)" explicit; `mmd_test_nd(x_cols, y_cols, kernel=)` (0.11.0) |
| "MMD two-sample test with a Laplacian or polynomial kernel" | `polars-statistics-hypothesis-tests` | CORRECT — "MMD (several kernels ...)" explicit; `mmd_test(..., kernel="laplacian")` (0.11.0) |
| "Show both one-sided test statistics and p-values of my TOST" | `polars-statistics-hypothesis-tests` | CORRECT — "TOST equivalence tests" explicit; `lower_statistic` / `lower_p_value` / `upper_statistic` / `upper_p_value` / `df` (0.11.0) |
| "Expected counts and Pearson residuals of a chi-square test of independence" | `polars-statistics-hypothesis-tests` | CORRECT — "chi-square" explicit; `chisq_test` returns `expected` / `residuals` matrices (0.11.0) |
| "Standard error and confidence interval of Cohen's kappa" | `polars-statistics-hypothesis-tests` | CORRECT — categorical tests live here; `cohen_kappa` `se`, `ci_lower`, `ci_upper` (0.11.0), with the gotcha that `statistic` is now z and the SE differs from `psych::cohen.kappa` |
| "Confidence interval and degrees of freedom of a Welch t-test in group_by" | `polars-statistics-hypothesis-tests` | CORRECT — "t-tests" explicit; `ttest_ind` returns `df`, `mean_x`, `mean_y`, `ci_lower`, `ci_upper` (0.11.0) |
| "Resample several columns jointly with the same stationary-bootstrap indices" | `polars-statistics-hypothesis-tests` | CORRECT — "block (stationary/circular/moving-block) bootstrap" explicit; `StationaryBootstrap.sample_indices(n)` (0.11.0) |
| "Two-sided p-value of the Clark-West test" | `polars-statistics-hypothesis-tests` | CORRECT — forecast comparison lives here; `clark_west` `p_value_two_sided` (0.11.0) |

### Family: ANOVA

| Prompt | Routes to | Verdict |
|--------|-----------|---------|
| "Run one-way ANOVA across three treatment groups" | `polars-statistics-anova` | CORRECT — "one-way ANOVA" explicit |
| "Two-way ANOVA with factor A and factor B interaction" | `polars-statistics-anova` | CORRECT — "two-way ANOVA" explicit |
| "Repeated-measures ANOVA for within-subjects experiment" | `polars-statistics-anova` | CORRECT — "repeated-measures ANOVA" explicit |
| "Intraclass correlation coefficient for three raters" | `polars-statistics-anova` | CORRECT — "intraclass correlation coefficient (ICC)" explicit |
| "Welch's ANOVA when group variances are unequal" | `polars-statistics-anova` | CORRECT — "one-way ANOVA (Fisher or Welch)" explicit |
| "Which pairs of groups differ after ANOVA?" | `polars-statistics-anova` | CORRECT — "post-hoc pairwise comparisons" explicit; `tukey_hsd`/`pairwise_t_test` documented |
| "Dunn's test after Kruskal-Wallis" | `polars-statistics-anova` | CORRECT — "Dunn's test" explicit; cross-referenced from the hypothesis-tests skill's `kruskal_wallis` section |
| "Benjamini-Hochberg adjust these p-values" | `polars-statistics-anova` | CORRECT — "p-value adjustment (p_adjust)" explicit; `method="BH"` documented |
| "Pairwise t-tests with a 95% confidence interval for each mean difference" | `polars-statistics-anova` | CORRECT — "pairwise t-tests with confidence intervals" explicit; `pairwise_t_test(..., conf_level=)` |
| "Adjust these 5 p-values as if 20 hypotheses had been tested" | `polars-statistics-anova` | CORRECT — "p_adjust, including R's n = total number of hypotheses" explicit |
| "Huynh-Feldt corrected repeated-measures ANOVA" | `polars-statistics-anova` | CORRECT — "repeated-measures ANOVA with Greenhouse-Geisser / Huynh-Feldt sphericity corrections" explicit |
| "Cell means and marginal means of a two-way ANOVA" | `polars-statistics-anova` | CORRECT — "two-way ANOVA" explicit; `cell_means`, `marginal_means_a` / `_b`, total row (0.11.0) |
| "Greenhouse-Geisser corrected degrees of freedom and Mauchly chi-square for a repeated-measures ANOVA" | `polars-statistics-anova` | CORRECT — "Greenhouse-Geisser / Huynh-Feldt sphericity corrections" explicit; `gg_df_num`, `gg_df_den`, `mauchly_chi_square`, `mauchly_df` (0.11.0) |
| "Group sizes and group means alongside a one-way ANOVA" | `polars-statistics-anova` | CORRECT — "one-way ANOVA" explicit; `group_sizes`, `group_means`, `grand_mean`, `ss_total` (0.11.0) |

### Family: Regression

| Prompt | Routes to | Verdict |
|--------|-----------|---------|
| "Fit OLS per group using group_by" | `polars-statistics-regression` | CORRECT — "OLS" and "Polars expressions" explicit |
| "Logistic regression for binary outcome prediction" | `polars-statistics-regression` | CORRECT — "GLM (logistic...)" explicit |
| "Ridge regression with L2 regularization, lambda=0.5" | `polars-statistics-regression` | CORRECT — "Ridge" explicit |
| "Fit model using R-style formula y ~ x1 * x2" | `polars-statistics-regression` | CORRECT — "R-style formulas with interactions" explicit |
| "Cook's distance and VIF to detect influential points" | `polars-statistics-regression` | CORRECT — "diagnostics" implied; no other skill covers regression diagnostics |
| "Quantile regression at tau=0.9" | `polars-statistics-regression` | CORRECT — "Quantile" explicit |
| "Fit Poisson GLM for count data" | `polars-statistics-regression` | CORRECT — "Poisson" explicit |
| "Get standard errors for a Huber regression" | `polars-statistics-regression` | CORRECT — "standard errors...for Huber/RANSAC robust fits" explicit |
| "p-values for GLMM fixed effects" | `polars-statistics-regression` | CORRECT — "p-values for...GLMM fixed effects" explicit |
| "Leverage of new observations for an OLS fit" | `polars-statistics-regression` | CORRECT — "leverage/variance diagnostics for OLS/WLS/Ridge" explicit |
| "Fit a Weibull survival model with right-censored times" | `polars-statistics-regression` | CORRECT — "AFT survival regression with censoring" explicit |
| "Poisson regression with an exposure offset" | `polars-statistics-regression` | CORRECT — "penalized GLM with priors and offsets" explicit |
| "Bayesian-style GLM with a normal prior on a coefficient" | `polars-statistics-regression` | CORRECT — "penalized GLM with priors" explicit |
| "Predict median survival time per customer" | `polars-statistics-regression` | CORRECT — "AFT survival regression" explicit; `predict_median`/`aft_predict_median` documented in the API reference |
| "broom::augment-style diagnostics for my Poisson model" | `polars-statistics-regression` | CORRECT — "broom::augment-style per-observation diagnostics (augment)" explicit |
| "Shrink per-store estimates toward the mean (empirical Bayes)" | `polars-statistics-regression` | CORRECT — "empirical-Bayes shrinkage (eb_shrink)" explicit |
| "Negative binomial mixed model with exposure offset" | `polars-statistics-regression` | CORRECT — "GLMM mixed models (including Negative Binomial/Gamma/Tweedie families with an offset)" explicit |
| "What family / link did this model use?" | `polars-statistics-regression` or `polars-statistics-results` | CORRECT — "a model_info summary of what was fit" explicit in regression; `polars-statistics-results` also documents `model_info`/`.to_dict()` on PyModel classes |
| "Standard errors and a confidence band for the fitted values of my logistic model" | `polars-statistics-regression` | CORRECT — "prediction standard errors (predict_se, se=True)" explicit |
| "Cluster-robust standard errors by firm and year" | `polars-statistics-regression` | CORRECT — "one/multi-way cluster covariance" explicit; `OLS.cluster_vcov` |
| "HC3 heteroskedasticity-consistent covariance for an OLS fit" | `polars-statistics-regression` | CORRECT — "robust HC ... covariance" explicit; `OLS.hc_vcov(x, "hc3")` |
| "F test: does adding x2 and x3 improve the model with x1?" | `polars-statistics-regression` | CORRECT — "nested F tests" explicit; `ps.nested_f_test` |
| "Type II ANOVA table for my linear regression" | `polars-statistics-regression` | CORRECT — "Type I/II ANOVA tables" explicit; see the ANOVA-table routing note |
| "Breusch-Pagan test for heteroskedasticity" | `polars-statistics-regression` | CORRECT — "Breusch-Pagan/White heteroskedasticity tests" explicit |
| "Is my logistic regression data perfectly separated?" | `polars-statistics-regression` | CORRECT — "exact logistic separation detection" explicit; `ps.detect_separation` |
| "Leave-one-out residuals and PRESS for a ridge fit" | `polars-statistics-regression` | CORRECT — "leave-one-out fits and PRESS" explicit; `Ridge.loo` |
| "Data for a partial-residual or added-variable plot" | `polars-statistics-regression` | CORRECT — "partial-residual/added-variable diagnostics" explicit |
| "Quasi-Poisson standard errors for overdispersed counts" | `polars-statistics-regression` | CORRECT — "Poisson" explicit; `Poisson(estimate_dispersion=True)` documented |
| "Credible intervals for a BayesianRidge fit" | `polars-statistics-regression` | CORRECT — no other skill covers regression models; `credible_intervals(level)` documented |
| "Cox proportional hazards model with strata and cluster-robust standard errors" | `polars-statistics-regression` | CORRECT — "Cox proportional hazards (coxph, ...)" explicit; `CoxPH` / `ps.coxph(..., strata=, cluster=)` (0.11.0) |
| "Check the proportional hazards assumption (cox.zph)" | `polars-statistics-regression` | CORRECT — "cox_zph" explicit; `ps.cox_zph` / `CoxPH.cox_zph(transform=)` (0.11.0) |
| "Predicted survival curve for a new patient from a Cox model" | `polars-statistics-regression` | CORRECT — "CoxPH with ... survfit curves" explicit; `CoxPH.predict_survival`, `ps.coxph_predict(type="survival", t=)` (0.11.0) |
| "AFT predicted survival curve at several times per customer" | `polars-statistics-regression` | CORRECT — "AFT survival regression" explicit; `AFT.survival_curve`, `ps.aft_predict_survival_curve(times=)` (0.11.0) |
| "Cluster-robust standard errors for a Poisson GLM by hospital" | `polars-statistics-regression` | CORRECT — "one/multi-way cluster covariance" explicit; `Poisson.cluster_vcov(x, y, clusters)` (0.11.0) |
| "Likelihood-ratio test of two nested logistic models" | `polars-statistics-regression` | CORRECT — no other skill covers GLM model comparison; `lr_test(reduced)` / `ps.lr_test` (0.11.0) |
| "Rao score test for adding a variable to a GLM" | `polars-statistics-regression` | CORRECT — GLM inference lives here; `score_test(x, y, x_add)` / `ps.glm_score_test` (0.11.0) |
| "Profile-likelihood confidence intervals for logistic regression coefficients" | `polars-statistics-regression` | CORRECT — "GLM (logistic ...)" explicit; `profile_confint` / `ps.profile_confint` (R `confint(glm)`, 0.11.0) |
| "Wald test of the linear hypothesis b1 = b2 after a GLM fit" | `polars-statistics-regression` | CORRECT — regression inference lives here; `wald_test(contrast, rhs=)` / `ps.wald_test` (R `car::linearHypothesis`, 0.11.0) |
| "Standard errors and p-values for quantile regression coefficients" | `polars-statistics-regression` | CORRECT — "Quantile" explicit; `Quantile.inference(se="nid")`, `ps.quantile_summary(se=)` (quantreg `summary.rq`, 0.11.0) |
| "Coefficients of quantile regression over a grid of tau values" | `polars-statistics-regression` | CORRECT — "Quantile" explicit; `Quantile.process`, `ps.quantile_process` (0.11.0) |
| "Keep residuals aligned with the input rows when X has NaN (na.exclude)" | `polars-statistics-regression` | CORRECT — PyModel fit options live here; `na_action="exclude"` on OLS / WLS / Ridge / ElasticNet / classic GLMs (0.11.0) |
| "Belsley-Kuh-Welsch variance-decomposition proportions for collinearity" | `polars-statistics-regression` | CORRECT — regression diagnostics live here; `ps.variance_decomposition` (0.11.0) |
| "Gamma GLM per group for positive skewed costs" | `polars-statistics-regression` | CORRECT — "any GLM" explicit; `ps.gamma`, `ps.gamma_summary`, `ps.gamma_predict` (0.11.0) |
| "GLMM with adaptive Gauss-Hermite quadrature (lme4 nAGQ)" | `polars-statistics-regression` | CORRECT — "GLMM mixed models" explicit; `GLMM(n_agq=)` (0.11.0) |
| "Ridge regression with glmnet's lambda scaling" | `polars-statistics-regression` | CORRECT — "Ridge" explicit; `lambda_scaling="glmnet"` (0.11.0) |
| "Proportional odds model for a low/medium/high satisfaction rating" | `polars-statistics-regression` | CORRECT — "ordinal regression (proportional odds / cumulative link rms::orm and MASS::polr" explicit; `ps.ordinal`, `Ordinal` (0.14.0) |
| "Translate my MASS::polr thresholds — why do the intercepts have the opposite sign?" | `polars-statistics-regression` | CORRECT — "MASS::polr" explicit; `Ordinal.thresholds = -intercepts`, sign convention in Gotchas (0.14.0) |
| "Test the proportional-odds (parallel slopes) assumption" | `polars-statistics-regression` | CORRECT — "proportional odds" explicit; `ps.ordinal_po_test`, `Ordinal.proportional_odds_test` (0.14.0) |
| "Continuation-ratio model for disease stage" | `polars-statistics-regression` | CORRECT — "continuation-ratio" explicit; `ps.continuation_ratio`, `ContinuationRatio` (0.14.0) |
| "Multinomial logistic regression for three unordered product choices" | `polars-statistics-regression` | CORRECT — "multinomial logistic regression" explicit; `ps.multinomial_logistic`, `MultinomialLogistic` (0.14.0) |
| "Repeated measures per patient with AR(1) correlated errors (nlme::gls)" | `polars-statistics-regression` | CORRECT — "GLS for longitudinal data (nlme::gls AR(1)..." explicit; `ps.gls`, `GLS` (0.14.0) |
| "How much of the treatment effect is mediated by engagement? (ACME / ADE)" | `polars-statistics-regression` | CORRECT — "causal mediation analysis (mediate: ACME/ADE)" explicit; `ps.mediate`, `Mediation` (0.14.0) |
| "Predicted category probabilities from an ordinal model per row" | `polars-statistics-regression` | CORRECT — "ordinal regression" explicit; `ps.ordinal_predict_proba`, `Ordinal.predict_proba` (0.14.0) |
| "Mean and median of an ordinal outcome (rms Mean.orm / Quantile.orm)" | `polars-statistics-regression` | CORRECT — "cumulative link rms::orm" explicit; `ps.ordinal_predict(type=...)` (0.14.0) |
| "Cluster-robust standard errors for a proportional odds model (robcov)" | `polars-statistics-regression` | CORRECT — "ordinal regression" + "one/multi-way cluster covariance" explicit; `Ordinal(cluster=)` / `cluster_vcov` (0.14.0) |
| "Class probabilities from a multinomial logit fitted per region" | `polars-statistics-regression` | CORRECT — "multinomial logistic regression" explicit; `ps.multinomial_logistic_predict` (0.14.0) |
| "GLS with unequal variances per treatment arm (varIdent) and REML" | `polars-statistics-regression` | CORRECT — "GLS for longitudinal data (nlme::gls" explicit; `GLS` / `ps.gls` variance functions (0.14.0) |
| "Bootstrap BCa confidence interval for the indirect effect" | `polars-statistics-regression` | CORRECT — "causal mediation analysis (mediate: ACME/ADE)" explicit; `ps.mediate_summary`, `Mediation` (0.14.0) |
| "Model age with a 4-knot restricted cubic spline like rms::rcs" | `polars-statistics-regression` | CORRECT — "regression-spline terms (rms rcs/lsp, B-splines)" explicit; `ps.rcs`, formula `rcs(age, 4)` (0.14.0) |
| "Which knots does rcspline.eval place for 5 knots, per site?" | `polars-statistics-regression` | CORRECT — "rms rcs" explicit; `ps.rcs_knots` in `group_by` (0.14.0) |
| "Test all spline columns of age as one chunk / which columns belong to which term?" | `polars-statistics-regression` | CORRECT — "the Terms term structure" explicit; `ps.terms(...).anova_kwargs()` with `ps.anova_table` (0.14.0) |
| "B-spline features like sklearn SplineTransformer per group" | `polars-statistics-regression` | CORRECT — "B-splines" explicit; `ps.bspline`, formula `bs(x, 5)` (0.14.0) |
| "Which Box-Cox lambda should I use, with a confidence interval?" | `polars-statistics-regression` | CORRECT — "Box-Cox profile" explicit; `ps.box_cox` (MASS::boxcox) (0.14.0) |
| "Back-transform predictions of a log model to the mean on the original scale" | `polars-statistics-regression` | CORRECT — "smearing back-transformation" explicit; `ps.smearing_estimate` (0.14.0) |
| "Find optimal transformations of y and x like Hmisc::areg" | `polars-statistics-regression` | CORRECT — "areg optimal transformations" explicit; `ps.areg`, `Areg` (0.14.0) |
| "anova.rms chunk test of age with its nonlinear part and interactions" | `polars-statistics-regression` | CORRECT — "rms anova Wald chunk tests per term (wald_anova)" explicit; `ps.wald_anova` (0.15.0) |
| "Backward variable selection by AIC on whole terms like rms fastbw" | `polars-statistics-regression` | CORRECT — "fastbw backward step-down" explicit; `ps.fastbw`, `ps.fastbw_from_fit` (0.15.0) |
| "Inter-quartile odds ratios for every predictor like summary(lrm fit)" | `polars-statistics-regression` | CORRECT — "summary.rms effects" explicit; `ps.rms_summary(..., model="logistic")` (0.15.0) |
| "Plot the partial effect of age with a simultaneous confidence band" | `polars-statistics-regression` | CORRECT — "Predict curves" explicit; `ps.rms_predict(..., simultaneous=True)` (0.15.0) |
| "Draw a nomogram with a risk axis for my logistic model" | `polars-statistics-regression` | CORRECT — "nomograms" explicit; `ps.rms_nomogram(..., fun="plogis")` (0.15.0) |
| "Choose the penalty for the nonlinear spline terms by effective AIC (pentrace)" | `polars-statistics-regression` | CORRECT — "rms penalized ols / lrm with pentrace" explicit; `ps.pentrace`, `ps.rms_penalized` (0.15.0) |
| "Bootstrap-validate my risk model's Dxy and calibration slope (optimism)" | `polars-statistics-regression` | CORRECT — "validate / calibrate ... resampling validation" explicit; `ps.rms_validate`, `ps.rms_calibrate` (0.15.0) |

### Family: Results

| Prompt | Routes to | Verdict |
|--------|-----------|---------|
| "How do I unnest a result struct from group_by().agg()?" | `polars-statistics-results` | CORRECT — "unnest result columns" explicit |
| "Extract p_value from a hypothesis test result struct" | `polars-statistics-results` | CORRECT — "extract struct fields" explicit |
| "Convert my fitted OLS model to a Python dict" | `polars-statistics-results` | CORRECT — "call to_dict()...on PyModel classes" explicit |
| "Get a summary table from a fitted regression model" | `polars-statistics-results` | CORRECT — "summary() on PyModel classes" explicit |
| "I'm getting PyRuntimeError: Model not fitted" | `polars-statistics-results` | CORRECT — "handle PyRuntimeError for unfitted models" explicit |
| "Turn the list-valued result of ps.acf or ps.anova_table into one row per lag/term" | `polars-statistics-results` | CORRECT — "unnest result columns" explicit; the list-valued example shows unnest + explode |
| "My code reads struct fields by position and broke after upgrading" | `polars-statistics-results` | CORRECT — "extract struct fields" explicit; the gotcha lists the trailing fields added in 0.10.0 |
| "Turn the Kaplan-Meier result into one row per time point" | `polars-statistics-results` | CORRECT — "unnest result columns" explicit; the list-valued note covers `kaplan_meier` / `log_rank` (explode all list fields together) |
| "Which fields does ps.coxph_summary or ps.quantile_summary(se='nid') return?" | `polars-statistics-results` | CORRECT — "extract struct fields" explicit; the output field reference lists the 0.11.0 regression and survival structs |
| "Which fields does ps.val_prob or ps.lrm_stats return?" | `polars-statistics-results` | CORRECT — "extract struct fields" explicit; the evaluation output-field section lists every 0.14.0 evaluation struct |
| "Turn ps.roc_curve / ps.calibration_curve output into one row per point for plotting" | `polars-statistics-results` | CORRECT — "unnest result columns" explicit; unnest then explode the parallel list fields (0.14.0) |

---

## Routing Notes

**Known ambiguity — Kruskal-Wallis:** A user asking "compare three or more groups
nonparametrically" could route to either `polars-statistics-hypothesis-tests` (which owns
`kruskal_wallis`) or `polars-statistics-anova` (which documents the parametric ANOVA
context). The hypothesis-tests skill description mentions "Kruskal-Wallis" explicitly;
anova does not. No description change needed — routing resolves correctly.

**Known ambiguity — ICC:** ICC is documented in both `polars-statistics-anova` (via
`ps.icc()` expression) and `polars-statistics-hypothesis-tests` (Group D correlation
section). Only the anova description names "intraclass correlation coefficient (ICC)"
explicitly; the hypothesis-tests description covers it under the broader "correlation
tests" phrasing. Either skill provides correct usage; the anova skill is the primary home
for the expression form, and its explicit ICC mention makes it the correct routing target.
No description change needed.

**Known ambiguity — Dunn's test:** A user asking "post-hoc test after Kruskal-Wallis" could
plausibly expect either `polars-statistics-hypothesis-tests` (which owns `kruskal_wallis`,
the omnibus test `dunn_test` follows) or `polars-statistics-anova` (which owns `dunn_test`
itself, alongside `tukey_hsd`/`pairwise_t_test`). By design, **all post-hoc / multiple-testing
functions live in `polars-statistics-anova`** — `dunn_test`, `tukey_hsd`, `pairwise_t_test`,
`p_adjust`, `ptukey`, `qtukey` — while `polars-statistics-hypothesis-tests` only owns the
omnibus `kruskal_wallis` test and cross-references `dunn_test` from its own skill. No
description change needed — the `polars-statistics-anova` description explicitly names
"Dunn's test" and "p-value adjustment (p_adjust)", and the hypothesis-tests skill's
`kruskal_wallis` section and gotcha both point to the anova skill by name.

**Known ambiguity — ANOVA table of a regression (0.10.0):** "ANOVA table for my linear
model" could route to `polars-statistics-anova` (named after ANOVA) or
`polars-statistics-regression`. `ps.anova_table` (Type I/II sums of squares of an OLS fit)
and `ps.nested_f_test` live in `polars-statistics-regression`, whose description names
"nested F tests and Type I/II ANOVA tables"; designed-experiment ANOVA (`one_way_anova`,
`two_way_anova`, `repeated_measures_anova`) stays in `polars-statistics-anova`, whose
"See also" points to the regression skill for `anova_table`.

**Known ambiguity — residual diagnostics (0.10.0):** autocorrelation tests on residuals
(`durbin_watson_test`, `ljung_box`, `acf`) live in `polars-statistics-hypothesis-tests`,
which names "Durbin-Watson" and "Ljung-Box/Box-Pierce"; heteroskedasticity tests
(`breusch_pagan`, `white_test`) live in `polars-statistics-regression`, which names
"Breusch-Pagan/White heteroskedasticity tests". The getting-started Model Selection Matrix
points to both.

**Known ambiguity — separation:** `ps.detect_separation` (0.10.0, exact LP check) and the
older `ps.check_binary_separation` heuristic are both documented in
`polars-statistics-regression`; prefer `detect_separation`.

**Known ambiguity — model evaluation vs. model fitting (0.14.0):** "evaluate my logistic
model" can mean fitting diagnostics or scoring predictions. Scores, curves, metric suites
and Harrell's indexes (`auc`, `roc_curve`, `classification_metrics`, `concordance`,
`lrm_stats`, `val_prob`, ...) live in `polars-statistics-hypothesis-tests`, whose
description names "model evaluation"; the models that produce the predictions (`logistic`,
`Ordinal`, `MultinomialLogistic`, `coxph` with its own `concordance` field) live in
`polars-statistics-regression`. Each skill points to the other.

**Known ambiguity — survival (0.11.0):** "survival analysis" can mean an unadjusted curve
or a covariate model. Kaplan-Meier curves and the log-rank test (`kaplan_meier`,
`log_rank`) live in `polars-statistics-hypothesis-tests`, whose description names them;
Cox PH (`CoxPH`, `coxph*`, `cox_zph`) and AFT (`AFT`, `aft*`, survival curves and
quantiles) live in `polars-statistics-regression`, whose description names "AFT survival
regression" and "Cox proportional hazards". Each skill points to the other.

**No mis-routes detected** — all 146 test prompts resolve to the correct skill based on the
current `description` fields. The 0.10.0 surface was routed by extending the hypothesis-tests, anova and regression
descriptions (one-sample t-test, distribution, autocorrelation and forecast-comparison tests;
pairwise CIs and `p_adjust` `n`; prediction SEs, robust covariance, model comparison,
heteroskedasticity, separation and LOO diagnostics). The 0.11.0 surface adds 31 prompts: Wasserstein,
multivariate / multi-kernel MMD, the new statistics output fields, ANOVA tables' new
fields, Cox PH, AFT curves, GLM likelihood / score / Wald inference, quantile inference,
`na_action`, variance decomposition, Gamma GLM, GLMM `nAGQ` and the 0.11.0 version
notes. The 0.14.0 surface adds 35 prompts: model evaluation (scores, curves, AUC
null distribution, metric suites, Harrell's indexes, and the not-yet-available partial
AUC and calibrators), ordinal / continuation-ratio / multinomial / GLS / mediation models,
their result fields and the 0.14.0 version notes; it was routed by extending the
hypothesis-tests and regression descriptions.

---

## Verification Criteria

To confirm ROUTING.md is complete and current:

```bash
# At least 6 table rows in the routing table
grep -c '^| ' plugins/polars-statistics/skills/ROUTING.md

# All 5 skill families represented
grep -l 'polars-statistics-getting-started\|polars-statistics-hypothesis-tests\|polars-statistics-anova\|polars-statistics-regression\|polars-statistics-results' \
     plugins/polars-statistics/skills/ROUTING.md

# All skill frontmatters valid (name, description, version present)
for f in plugins/polars-statistics/skills/*/SKILL.md; do
  grep -q '^name:' "$f" && grep -q '^description:' "$f" && grep -q '^version:' "$f" \
    && echo "OK: $f" || echo "MISSING FIELDS: $f"
done
```
