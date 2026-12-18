---
name: polars-statistics-regression
description: Use polars-statistics regression — fit OLS, Ridge, Lasso, Elastic Net, WLS, RLS, BLS, NNLS, Quantile, Huber, PLS, ALM, or any GLM (logistic, Poisson, Negative Binomial, Tweedie, Probit, Cloglog, penalized GLM with priors and offsets), AFT survival regression with censoring, Cox proportional hazards (coxph, cox_zph, CoxPH with residuals and survfit curves), ordinal regression (proportional odds / cumulative link rms::orm and MASS::polr, continuation-ratio), multinomial logistic regression, GLS for longitudinal data (nlme::gls AR(1)/compound-symmetry/unstructured correlation), causal mediation analysis (mediate: ACME/ADE), or GLMM mixed models (including Negative Binomial/Gamma/Tweedie families with an offset), as Polars expressions or as PyModel classes; use R-style formulas with interactions, polynomial and regression-spline terms (rms rcs/lsp, B-splines) and the Terms term structure, rms anova Wald chunk tests per term (wald_anova), fastbw backward step-down, summary.rms effects, contrast.rms, Predict curves and nomograms, rms penalized ols / lrm with pentrace, and validate / calibrate / calibrate.cph / bootcov resampling validation; Box-Cox profile, smearing back-transformation and areg optimal transformations; get standard errors and p-values for Huber/RANSAC robust fits and GLMM fixed effects, or leverage/variance diagnostics for OLS/WLS/Ridge; get broom::augment-style per-observation diagnostics (augment) for any supported model, a model_info summary of what was fit, or empirical-Bayes shrinkage (eb_shrink) of noisy per-group estimates; get prediction standard errors (predict_se, se=True), robust HC and one/multi-way cluster covariance, nested F tests and Type I/II ANOVA tables, Breusch-Pagan/White heteroskedasticity tests, exact logistic separation detection, leave-one-out fits and PRESS, and partial-residual/added-variable diagnostics; GLM likelihood-ratio/score/Wald tests and profile-likelihood CIs, quantile-regression inference (nid/iid/boot SEs, rq process), na_action missing-value handling and variance-decomposition collinearity diagnostics.
version: "0.15.0"
user-invocable: false
---

## Overview

polars-statistics exposes a full regression library through two orthogonal API styles:

- **Expression API** — decorate `group_by`/`over` pipelines; per-group fitting; results are Polars Struct columns.
- **PyModel API** — `from polars_statistics import OLS; m = OLS().fit(X, y)` — sklearn-style imperative interface returning numpy arrays.

All expression families have fit, tidy-summary, per-row predict, and R-formula variants. Diagnostics (VIF, Cook's distance, leverage, residual outliers) are standalone expressions. Since 0.10.0, model comparison (`nested_f_test`, `anova_table`) and specification tests (`breusch_pagan`, `white_test`, `detect_separation`) are expressions too, and OLS/WLS/Ridge/GLM PyModels add prediction SEs, robust/cluster covariance and LOO/PRESS diagnostics.

## When to use this skill

Route here when the task involves:

- Fitting or predicting with any regression model (linear, regularized, robust, GLM, mixed, demand, survival)
- Calling any PyModel class: OLS, Ridge, ElasticNet, WLS, RLS, BLS, Logistic, Poisson, NegativeBinomial, Tweedie, Probit, Cloglog, Gamma, PenalizedGLM, AFT, CoxPH, Ordinal, ContinuationRatio, MultinomialLogistic, GLS, Mediation, ALM, GLMM, Quantile, Huber, PLS, Isotonic, TheilSen, RANSAC, BayesianRidge, ARD, LARS, PassiveAggressive, LmDynamic, Aid, MomentAccumulator, StationaryBootstrap, CircularBlockBootstrap, MovingBlockBootstrap, PSpline
- Using any regression expression: ols, ridge, elastic_net, lasso, wls, rls, expanding_ols, bls, nnls, quantile, pls, huber, isotonic, logistic, logistic_regression, poisson, negative_binomial, tweedie, probit, cloglog, penalized_glm, alm, aft, coxph, coxph_summary, coxph_predict, cox_zph, ordinal, ordinal_summary, ordinal_predict, ordinal_predict_proba, ordinal_po_test, continuation_ratio, continuation_ratio_summary, continuation_ratio_predict, multinomial_logistic, multinomial_logistic_predict, gls, gls_summary, gls_predict, mediate, mediate_summary, lm_dynamic, aid, aid_anomalies, nested_f_test, anova_table, breusch_pagan, white_test, detect_separation
- R-style formula strings: `"y ~ x1 + x2"`, `"y ~ x1 * x2"`, `"y ~ poly(x, 2)"`
- Diagnostics: VIF, condition_number, leverage, Cook's distance, dffits, residual outliers, GLM residuals
- Summary (tidy coefficient tables): `*_summary` expressions
- Predictions with confidence/prediction intervals: `*_predict` expressions
- sklearn-to-polars migration for any regression class
- Survival / time-to-event data with right censoring (AFT: Weibull, log-normal, log-logistic, exponential; Cox PH with ties, strata, weights, offsets, counting-process data; Kaplan–Meier curves and log-rank tests as the first look, see Example 21)
- Count data with an exposure offset, or a Bayesian-style (Gaussian/Laplace) prior on a GLM coefficient (penalized GLM)
- Per-observation diagnostics for any fitted model — residuals, leverage, Cook's distance, DFFITS in one call (`ps.augment` / `.augment()`)
- What model/family/link a fitted PyModel actually used (`model_info`)
- Overdispersed counts or positive data with random effects and an exposure offset (`GLMM.negative_binomial`/`.gamma`/`.tweedie`)
- Shrinking noisy per-group/per-store estimates toward the overall mean (empirical Bayes, `ps.eb_shrink`)
- Rank-deficient / aliased designs for OLS or WLS (`alias_tolerance`)
- Standard errors / confidence intervals of predictions (`predict_se`, `se=True` on `*_predict`)
- Robust (HC) or clustered covariance matrices for OLS/WLS (`hc_vcov`, `cluster_vcov`)
- Cluster-robust covariance, LR / score / Wald tests and profile-likelihood CIs for GLMs (`.cluster_vcov`, `.lr_test`, `.score_test`, `.profile_confint`, `ps.lr_test`, `ps.glm_score_test`, `ps.profile_confint`, `ps.wald_test`)
- Comparing nested linear models or an ANOVA table of a regression (`ps.nested_f_test`, `ps.anova_table`)
- Testing for heteroskedasticity (`ps.breusch_pagan`, `ps.white_test`) or logistic separation (`ps.detect_separation`)
- Leave-one-out / PRESS cross-validation without refitting (`press`, `Ridge.loo`, augment `loo_*` fields)
- Partial-residual (component + residual) and added-variable plots (`partial_residuals`, `added_variable`)
- Ordered outcomes — proportional odds / cumulative link models (`Ordinal`, `ps.ordinal`; R `rms::orm`, `MASS::polr`), continuation-ratio models, the proportional-odds score test, class probabilities, predicted means and quantiles (0.14.0)
- Unordered multi-class outcomes — multinomial (softmax) logistic regression (`MultinomialLogistic`, `ps.multinomial_logistic`) (0.14.0)
- Repeated measures / longitudinal data with correlated errors within subjects — GLS (`GLS`, `ps.gls`; R `nlme::gls` with AR(1), CAR(1), compound symmetry, spatial or unstructured correlation and varIdent/varPower/varExp) (0.14.0)
- Causal mediation — how much of a treatment effect runs through a mediator (`Mediation`, `ps.mediate`; ACME, ADE, total effect, proportion mediated) (0.14.0)

## API Reference

### Universal PyModel Interface

Every PyModel class shares this interface (exceptions noted per class):

```python
# verify: skip -- PyModel reference (indented method chaining with unicode R² and type annotations is illustrative, not valid Python)
Model(hyperparams...)
  .fit(x, y)          -> Model  (chainable; x: np.ndarray shape (n,p), y: shape (n,))
  .predict(x)         -> np.ndarray
  .score(x, y)        -> float  (R²)
  .is_fitted()        -> bool
  .summary()          -> str    (human-readable coefficient table)
  .to_dict()          -> dict   (machine-readable; includes model_info since 0.8.0)
  .model_info         -> dict   (0.8.0) {"model_type": str, "family": str | None, "link": str}
```

Guard against unfitted access: accessing `.coefficients`, `.r_squared`, etc. on an unfitted model raises `PyRuntimeError("Model not fitted")`.

**`model_info` (0.8.0):** every PyModel class whose fitted type implements `HasModelInfo`
exposes `model_info -> dict`. `model_type` distinguishes classes that share a
family/link — e.g. `Logistic`/`Probit`/`Cloglog` all report `family="binomial"` but
`model_type` `"binomial"` with `link` `"logit"`/`"probit"`/`"cloglog"` respectively,
while `LogisticRegression` reports `model_type="logistic"` (the separate sklearn-style
solver). `family` is `None` for estimators with no likelihood family (e.g. `OLS`, `Ridge`,
`Quantile`, `TheilSen`) — `model_info` still reports `model_type`/`link` for those.

---

### Group 1 — Linear Models

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
OLS(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated — use add_intercept=
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    solve_method: str | None = None,      # "qr" | "svd" | "cholesky"
    alias_tolerance: float = 1e-7,        # (0.8.0) R lm's rank-deficiency tolerance -- see Gotchas
    rank_tolerance: float = 1e-10,        # (0.11.0) rank threshold of the svd/cholesky solvers
    na_action: str | None = None,         # (0.11.0) None = "omit" | "exclude" | "fail" | "pass" (R na.action);
                                           # same kwarg on WLS, Ridge, ElasticNet and the classic GLMs
)
  .fit(x, y) -> OLS
  .na_action, .n_na_removed               # (0.11.0) policy used and number of NaN rows dropped
  .fit_from_accumulator(acc: MomentAccumulator) -> OLS
  .hc_inference(x, hc_type: str = "hc1") -> dict   # hc_type: "hc0" | "hc1" | "hc2" | "hc3"
  .variance_factor() -> np.ndarray | None   # (p+1)x(p+1) with intercept, p x p without; None for moments-fits
  .leverage_new(x_new) -> np.ndarray        # hat-matrix leverage for new rows; ValueError on column-count mismatch
  .augment(x, y, residual_type: str | None = None) -> dict   # (0.8.0) broom::augment-style per-observation diagnostics
  # (0.10.0) inference & diagnostics surface -- every matrix is intercept-first, (p+1)x(p+1):
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict
      # R predict.lm(se.fit=TRUE); interval: "confidence" | "prediction"; scale: "response" | "link"
      # keys: fit, se_fit, lower, upper (arrays), df (residual df), residual_scale (sigma),
      #       level, interval, scale
  .vcov() -> np.ndarray | None             # sigma^2 (X'X)^-1, R vcov(lm); None for moments-fits
  .hc_vcov(x, hc_type="hc1") -> np.ndarray # sandwich::vcovHC; "hc0" | "hc1" | "hc2" | "hc3"
  .cluster_vcov(x, clusters, cluster_type="hc1", cadjust=True) -> np.ndarray
      # sandwich::vcovCL; clusters: integer array (n,) one-way, or (n, k) for k-way clustering;
      # cluster_type "hc0".."hc3"; cadjust=False + "hc0" == rms::robcov
  .partial_residuals(x, y) -> dict         # R residuals(type="partial"): terms, component (n,p), partial_residual (n,p)
  .added_variable(x, y) -> dict            # car::avPlots: terms, x_residual (n,p), y_residual (n,p), slope (p,) == coefficients
  .press(x, y) -> dict                     # exact LOO: press, press_rmse, loo_r_squared, n
  # Properties:
  .coefficients, .intercept
  .r_squared, .adj_r_squared, .mse, .rmse
  .f_statistic, .f_pvalue, .aic, .bic, .log_likelihood
  .p_values, .std_errors, .t_statistics
  .n_observations, .n_parameters
  .fitted_values, .residuals
  # Intercept inference + slope CIs (0.8.0):
  .intercept_std_error, .intercept_t_statistic, .intercept_p_value, .intercept_conf_interval
  .conf_interval_lower, .conf_interval_upper   # feature-coefficient CIs at confidence_level
  .model_info                                  # (0.8.0) {"model_type": "ols", "family": None, "link": "identity"}

Ridge(
    lambda_: float = 1.0,                 # regularization strength
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    conditioning_aware: tuple[float, float] | None = None,  # (0.10.0) (lambda_small, cond_threshold):
                                          # use lambda_small when cond(X) < cond_threshold, else lambda_
    solve_method: str | None = None,      # (0.11.0) "qr" | "svd" | "cholesky"
    lambda_scaling: str = "raw",          # (0.11.0) "glmnet": ||y-Xb||^2 + n*lambda*||b||^2
    na_action: str | None = None,         # (0.11.0) see OLS
)
  .fit(x, y) -> Ridge
  .residuals, .fitted_values, .na_action, .n_na_removed   # (0.11.0)
  .vcov() -> np.ndarray | None             # (0.11.0) sigma^2 * M (sandwich for lambda_>0), intercept first
  .select_lambda(x) -> float               # (0.11.0) lambda a fit on x would use; no fit needed
  .gram_condition_number(x) -> float       # (0.11.0) kappa(X'X) of the centred design; inf if rank-deficient
  .fit_from_accumulator(acc: MomentAccumulator) -> Ridge
  .hc_inference(x, hc_type: str = "hc1") -> dict
  .variance_factor() -> np.ndarray | None   # same contract as OLS.variance_factor()
  .leverage_new(x_new) -> np.ndarray
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0) same keys as OLS
  .loo(x, y) -> dict                        # (0.10.0) exact ridge LOO: leverage, loo_residual, loo_fitted,
                                             # press, press_rmse, loo_r_squared, n
  .effective_lambda                          # (0.10.0) the lambda actually used (== lambda_ unless conditioning_aware)
  .coefficients, .intercept, .r_squared, .adj_r_squared, .lambda_value
  .model_info                              # (0.8.0) {"model_type": "ridge", "family": None, "link": "identity"}
  # Inference getters (sandwich SEs; see the lambda_>0 gotcha below):
  .std_errors, .intercept_std_error        # always populated when compute_inference=True
  .p_values, .t_statistics                 # None when lambda_ > 0 (no valid t-test on shrunken coefficients)

ElasticNet(
    lambda_: float = 1.0,                 # total regularization strength
    alpha: float = 0.5,                   # L1 ratio: 0 = Ridge, 1 = Lasso
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 1000,
    tol: float = 1e-4,
    lambda_scaling: str = "raw",          # (0.11.0) "glmnet": glmnet's objective (standardize=FALSE)
    na_action: str | None = None,         # (0.11.0) see OLS
)
  .fit(x, y) -> ElasticNet               # (0.10.0) coordinate descent -- see "v0.10.0 behaviour changes"
  .residuals, .fitted_values, .na_action, .n_na_removed   # (0.11.0)
  .coefficients, .intercept, .r_squared, .lambda_value, .alpha_value
  .n_nonzero                              # (0.11.0) non-zero slopes (glmnet df)
  .model_info   # (0.8.0)

WLS(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    alias_tolerance: float = 1e-7,        # (0.8.0) same contract as OLS.alias_tolerance
    solve_method: str | None = None,      # (0.11.0) "qr" | "svd" | "cholesky"
    na_action: str | None = None,         # (0.11.0) see OLS; weights are row-aligned, so NaN rows raise
)
  .fit(x, y, weights) -> WLS             # 3-ARG fit — weights is required, not optional
  # (0.11.0) fit statistics as OLS (R summary(lm(weights=w))): .adj_r_squared, .mse, .rmse,
  #   .f_statistic, .f_pvalue, .aic, .bic, .log_likelihood, .residuals, .fitted_values,
  #   .n_observations, .n_parameters; .weights -> the fit's weights
  .hc_inference(x, hc_type: str = "hc1") -> dict
  .variance_factor() -> np.ndarray | None   # same contract as OLS.variance_factor()
  .leverage_new(x_new) -> np.ndarray
  .augment(x, y, weights=None, residual_type: str | None = None) -> dict   # (0.8.0) weights defaults to the fit's own weights
  # (0.10.0) same signatures and keys as OLS (the fit's weights are used throughout):
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict
  .vcov(), .hc_vcov(x, hc_type="hc1"), .cluster_vcov(x, clusters, cluster_type="hc1", cadjust=True)
  .partial_residuals(x, y), .added_variable(x, y), .press(x, y)
  .coefficients, .intercept, .r_squared
  # Intercept inference + slope CIs + model_info (0.8.0, same contract as OLS):
  .intercept_std_error, .intercept_t_statistic, .intercept_p_value, .intercept_conf_interval
  .conf_interval_lower, .conf_interval_upper, .p_values, .std_errors, .t_statistics
  .model_info

RLS(
    forgetting_factor: float = 1.0,       # 0 < factor <= 1; 1.0 = expanding OLS
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    initial_p_diagonal: float = 1e6,      # P0 = initial_p_diagonal * I (prior covariance diagonal)
)
  .fit(x, y) -> RLS
  .coefficients, .intercept, .r_squared, .forgetting_factor_value, .initial_p_diagonal_value
  .update(x_row, y_new) -> float          # (0.11.0) online update; returns the PRE-update prediction;
                                           # non-finite row skipped (returns NaN); fit stats stay batch
  .p_matrix                               # (0.11.0) current P (inverse covariance), intercept first

BLS(
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 1000,
    tol: float = 1e-6,
    lower_bounds: list[float] | None = None,  # (0.11.0) one per FEATURE (+-inf = unbounded);
    upper_bounds: list[float] | None = None,  #   override lower_bound / upper_bound; intercept unbounded
)
  .fit(x, y) -> BLS
  .nnls(with_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-6) -> BLS
  .coefficients, .intercept, .r_squared
```

---

### Group 2 — Robust & Sklearn-style Solvers

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
Quantile(
    tau: float = 0.5,                     # quantile to fit (0 < tau < 1)
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iterations: int = 100,            # NOTE: max_iterations, not max_iter
    tolerance: float = 1e-6,             # NOTE: tolerance, not tol
    alpha: float = 0.0,                   # (0.10.0) L1 penalty, sklearn QuantileRegressor(alpha=); >= 0
    epsilon: float = 1e-6,                # (0.11.0) IRLS warm-start smoothing (result = exact LP optimum)
)
  .fit(x, y, weights=None) -> Quantile   # (0.10.0) optional non-negative sample weights
  .coefficients, .intercept, .tau, .alpha
  .converged, .iterations                 # (0.11.0)
  .pseudo_r_squared, .check_loss, .fitted_values, .residuals
  .inference(x, y, se="nid", level=0.95, n_boot=200, seed=0) -> dict   # (0.11.0) quantreg summary.rq;
      # se: nid | iid | boot; keys estimate, std_error, statistic, p_value, conf_low, conf_high,
      # covariance, df_residual, bandwidth, sparsity, n_boot, se, tau, level (intercept first)
  .predict_interval(x, level=0.95) -> dict   # (0.11.0) predict.rq confidence; needs .inference() first
  .process(x, y, taus, se=None, level=0.95) -> dict   # (0.11.0) rq(tau=taus); len(taus) x k arrays
  Quantile.hall_sheather_bandwidth(tau, n) -> float   # (0.11.0) quantreg bandwidth.rq

Isotonic(
    increasing: bool = True,
    out_of_bounds: str = "clip",          # "clip" | "nan"
    tolerance: float = 1e-10,             # (0.11.0) x values closer than this are tied
)
  .fit(x, y, weights=None) -> Isotonic   # NOTE: single x (1-D), not *x; (0.11.0) weights = Iso::pava(y, w)
  .fit_2d(x, y, weights=None) -> Isotonic
  .predict(x) -> np.ndarray
  .predict_2d(x) -> np.ndarray
  .fitted_values, .residuals, .r_squared, .is_increasing, .x_thresholds, .y_values

Huber(
    epsilon: float = 1.35,
    alpha: float = 0.0001,                # regularization
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-5,
    compute_inference: bool = False,      # opt-in: MASS::rlm(method="XtX")-validated
    confidence_level: float = 0.95,
    scale: str = "mad",                   # (0.10.0) "mad" (fixed MAD scale) | "joint" (scale estimated
                                           # jointly with the coefficients, sklearn HuberRegressor)
)
  .fit(x, y) -> Huber
  .coefficients, .intercept, .r_squared, .mse, .rmse, .scale
  .n_outliers, .outliers, .epsilon
  .weights, .converged, .iterations      # (0.11.0) IRLS weights (MASS::rlm()$w) and convergence
  # Inference getters (None unless compute_inference=True; see Example 9):
  .std_errors, .t_statistics, .p_values
  .conf_interval_lower, .conf_interval_upper
  .intercept_std_error, .intercept_t_statistic, .intercept_p_value, .intercept_conf_interval

PLS(
    n_components: int = 2,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    tol: float = 1e-6,
    scale: bool = True,
)
  .fit(x, y) -> PLS
  .transform(x) -> np.ndarray
  .coefficients, .intercept, .r_squared, .n_components, .explained_variance_ratio
  # (0.11.0) SIMPLS internals (R plsr(method="simpls") up to component sign):
  .weights (p,k) [= $projection], .x_loadings (p,k), .y_loadings (k,), .scores (n,k), .x_means, .y_mean

TheilSen(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_subpopulation: int = 10000,
    n_subsamples: int | None = None,
    max_iter: int = 300,
    tol: float = 1e-3,
    random_state: int = 0,
    univariate_pairwise: bool = True,     # True = classical median-of-pairwise-slopes (Sen 1968);
                                           # False = sklearn's spatial-median-over-subsamples estimator
    compute_inference: bool = False,      # (0.10.0) opt-in confidence intervals
    confidence_level: float = 0.95,
    ci_method: str = "auto",              # (0.10.0) "auto" | "exact" | "bootstrap"; "auto" = "exact" for one
                                           # predictor (Sen 1968 / trend::sens.slope), pairs bootstrap otherwise
    n_bootstrap: int = 999,
)
  .fit(x, y) -> TheilSen
  .coefficients, .intercept, .r_squared, .mse, .rmse, .residuals
  # (0.10.0) inference getters, None unless compute_inference=True:
  .ci_method                               # "exact" | "bootstrap" -- the method actually used
  .conf_interval_lower, .conf_interval_upper, .t_statistics (Kendall z), .p_values
  .std_errors, .intercept_conf_interval    # bootstrap only; None for the exact interval
  .bootstrap_replicates                    # successful bootstrap replicates (bootstrap only)
  .converged, .iterations                  # (0.11.0) spatial-median iteration

RANSAC(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    min_samples: int | None = None,
    residual_threshold: float | None = None,
    max_trials: int = 100,
    stop_probability: float = 0.99,
    stop_n_inliers: int | None = None,
    random_state: int = 0,
    compute_inference: bool = False,
    confidence_level: float = 0.95,
)
  .fit(x, y) -> RANSAC
  .coefficients, .intercept, .r_squared, .inlier_mask, .n_inliers, .n_trials, .residuals
  # Fit statistics below are those of the inlier-only OLS fit (anofox-regression 0.5.14);
  # r_squared/n_observations above are also inlier-only, not whole-sample:
  .adj_r_squared, .mse, .rmse, .f_statistic, .f_pvalue, .aic, .bic, .log_likelihood
  # Same inference getters as Huber (None unless compute_inference=True):
  .std_errors, .t_statistics, .p_values
  .conf_interval_lower, .conf_interval_upper
  .intercept_std_error, .intercept_t_statistic, .intercept_p_value, .intercept_conf_interval
  .inlier_fit() -> OLS                  # a real fitted OLS instance on the inlier rows only;
                                         # coefficients/intercept/std_errors match RANSAC's own

BayesianRidge(
    fit_intercept: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    alpha_init: float | None = None,
    lambda_init: float | None = None,
)
  .fit(x, y) -> BayesianRidge
  .coefficients, .intercept, .r_squared, .residuals, .alpha_, .lambda_, .sigma_diag
  # (0.10.0, scikit-learn-validated; same two methods on ARD):
  .credible_intervals(level=0.95) -> dict  # level, sd, lower, upper (per coefficient),
                                            # intercept_sd, intercept_interval (lo, hi)
  .predict_std(x) -> np.ndarray            # predictive SD, sklearn predict(return_std=True)
  .sigma, .log_marginal_likelihood          # (0.11.0) sklearn sigma_ (p,p), scores_[-1]
  .converged, .iterations                   # (0.11.0) sklearn n_iter_

ARD(
    fit_intercept: bool = True,
    max_iter: int = 300,
    tol: float = 1e-3,
    alpha_1: float = 1e-6,
    alpha_2: float = 1e-6,
    lambda_1: float = 1e-6,
    lambda_2: float = 1e-6,
    threshold_lambda: float = 10000.0,
)
  .fit(x, y) -> ARD
  .coefficients, .intercept, .r_squared, .residuals, .alpha_, .lambdas
  .credible_intervals(level=0.95) -> dict, .predict_std(x) -> np.ndarray   # (0.10.0) as BayesianRidge
  .kept_features -> list[int], .sigma (k,k over KEPT features), .sigma_diag (p,; 0 if pruned)   # (0.11.0)
  .converged, .iterations                   # (0.11.0)
```

---

### Group 3 — Streaming & Online

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
LARS(
    method: str = "lar",                  # "lar" | "lasso"
    fit_intercept: bool = True,
    n_nonzero_coefs: int | None = None,
    alpha: float = 0.0,
    standardize: bool = False,
)
  .fit(x, y) -> LARS
  .coefficients, .intercept, .r_squared, .alphas
  .coefs_path                  # (0.11.0) (n_steps, p), step 0 = zeros; R lars(normalize=FALSE)$beta
  .active                      # (0.11.0) list[int], entry order (sklearn active_)
  .adj_r_squared, .mse, .rmse   # (0.8.0, anofox-regression 0.5.21 #65) now filled; previously NaN
  .model_info                  # (0.8.0)

PassiveAggressive(
    c: float = 1.0,                       # regularization (inverse strength)
    epsilon: float = 0.1,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 1000,
    tol: float = 1e-3,
    shuffle: bool = True,
    loss: str = "epsilon_insensitive",    # "epsilon_insensitive" | "squared_epsilon_insensitive"
    random_state: int = 0,
)
  .fit(x, y) -> PassiveAggressive
  .partial_fit(x_row, y_value) -> None   # online incremental update (single row)
  .predict_from_state(x) -> np.ndarray
  .coefficients, .intercept, .r_squared, .n_iter

MomentAccumulator(n_features: int)
  .push_row(x_row, y: float) -> None     # add one observation
  .merge(other: MomentAccumulator) -> None
  .clear() -> None
  .n, .n_features, .sum_x, .sum_y, .xtx, .xty
  # Used with: OLS.fit_from_accumulator(acc), Ridge.fit_from_accumulator(acc)
```

---

### Group 4 — Smoothers

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
PSpline(
    n_basis: int = 0,                     # 0 = auto-select
    penalty_order: int = 2,
    lambda_: float | None = None,         # None = GCV-selected
)
  .fit(x, y) -> PSpline                  # x: 1-D (n,) or single-column 2-D (n, 1) array
  .predict(x) -> np.ndarray              # x: (n,) or (n, 1) as for fit
  .coefficients, .r_squared, .rmse, .edf, .sigma2
  .lambda_                               # (0.10.0) smoothing parameter used: GCV-selected (mgcv `sp`) or the fixed lambda_
  # (0.11.0)
  .knots (p+4,), .covariance (p,p)       # mgcv Vp-style posterior covariance of the B-spline coefficients
  .predict_interval(x, level=0.95, interval="confidence") -> dict   # fit, se, lower, upper (mgcv se.fit)
  PSpline.from_parts(knots, coefficients, covariance, sigma2, edf, n_observations) -> PSpline
  # (0.10.0) the smoother is mgcv's s(x, bs="ps") -- fitted values differ from pre-0.10 releases
```

---

### Group 5 — GLM Models

**Shared surface (0.8.0), every class in this group:** `model_info -> dict`
(`{"model_type", "family", "link"}`); `.augment(x, y, residual_type=None) -> dict`
(keys `fitted`, `residual`, `resid_type`, `std_residual`, `stud_residual`, `leverage`,
`cooks_d`, `dffits`, then (0.10.0) `loo_residual`, `loo_fitted` (all-NaN for GLMs — exact LOO
is OLS/WLS only) and `approx_loo_fitted`, `approx_loo_residual` (one-step LOO approximation) —
`residual_type` defaults to `"deviance"` for every GLM);
`intercept_std_error`, `intercept_t_statistic` (Wald z for Logistic/Probit/Cloglog, t on
the residual df for Poisson/NegativeBinomial/Tweedie/Gamma), `intercept_p_value`,
`intercept_conf_interval`; `conf_interval_lower`/`conf_interval_upper` for the feature
coefficients. Every inference getter is `None` unless `compute_inference=True` (and the
`intercept_*` getters are additionally `None` without an intercept).

**Prediction standard errors (0.10.0):** `Logistic`, `Probit`, `Cloglog`, `Poisson`,
`NegativeBinomial`, `Tweedie` and `Gamma` have
`.predict_se(x, level=0.95, interval="confidence", scale="response") -> dict`, R
`predict.glm(se.fit = TRUE)`: keys `fit`, `se_fit`, `lower`, `upper` (arrays), `df` (`inf` —
GLM intervals use the normal quantile), `residual_scale` (`None` for GLMs), `level`,
`interval`, `scale`. `scale="link"` returns the linear predictor and its SE;
`scale="response"` maps the link-scale interval through the inverse link (so it stays inside
`[0, 1]` for binomial models) and gives `se_fit` by the delta method.
`interval="prediction"` raises `ValueError` for every GLM (linear models only).
`LogisticRegression` does not have `predict_se`; `PenalizedGLM` has it since 0.11.0.

**Offsets, weights, vcov and residuals (0.11.0), every classic GLM class (`Logistic`,
`Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`, `Gamma`, `Tweedie`):**
`.fit(x, y, weights=None, offset=None)` (NegativeBinomial: no `weights`; binomial
`weights` = numbers of trials with `y` a proportion, R `glm(cbind(s, f) ~ x)`);
`predict` / `predict_proba` / `predict_linear` / `predict_eta` take `offset=` for the new
rows (omitted = 0, NOT the training offset); `.vcov()` is a METHOD (R `vcov(glm)`,
intercept first, `None` without inference) — also on `LogisticRegression`; getters
`family` (dict: `name`, `link`, plus `theta` / `var_power` / `link_power`),
`prior_weights`, `converged`, `pearson_residuals`, `deviance_residuals`,
`working_residuals`; constructor `error_on_non_convergence=True` (`False` keeps the last
iterate with `converged=False`). Plus `Poisson(link="log"|"identity"|"sqrt")`,
`Gamma(link_power=None)` (0 = log default, -1 = inverse), `NegativeBinomial(theta_max_iter=,
theta_tolerance=)`, `.predict_linear` and `.overdispersion_ratio`, `Tweedie.predict_eta`.

```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(0)
x = rng.normal(size=(200, 2))
exposure = rng.uniform(0.5, 2.0, 200)
y = rng.poisson(np.exp(0.3 + 0.5 * x[:, 0]) * exposure).astype(float)

m = ps.Poisson().fit(x, y, offset=np.log(exposure))      # rate model
print(m.vcov().shape, m.family)                           # (3, 3) {'name': 'poisson', 'link': 'log'}
rates = m.predict(x[:5], offset=np.zeros(5))              # expected count per unit exposure

df = pl.DataFrame({"cost": np.exp(0.5 + 0.3 * x[:, 0]) * rng.gamma(4, 0.25, 200),
                   "x1": x[:, 0], "x2": x[:, 1]})
print(df.select(ps.gamma_summary("cost", "x1", "x2").alias("s")).explode("s").unnest("s"))
```

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
Logistic(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    max_iter: int = 25,
    tol: float = 1e-8,
    lambda_: float = 0.0,                 # L2 regularization
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Logistic   # y: binary 0/1, or proportions with weights = trials
  .predict(x, threshold: float = 0.5, offset=None) -> np.ndarray   # hard labels
  .predict_proba(x, offset=None) -> np.ndarray        # probabilities in [0,1]
  .predict_linear(x, offset=None) -> np.ndarray       # linear predictor (log-odds)
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0)
  .score(x, y, threshold: float = 0.5) -> float
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors
  .deviance_residuals, .pearson_residuals

LogisticRegression(
    penalty: str = ...,                   # "l1" | "l2" | "elasticnet" | "none"
    C: float = 1.0,                       # sklearn-style inverse regularization strength
    threshold: float = 0.5,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-8,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
  .fit(x, y) -> LogisticRegression
  .decision_function(x) -> np.ndarray
  .predict(x) -> np.ndarray
  .predict_proba(x) -> np.ndarray
  .score(x, y) -> float
  .n_iter

Poisson(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    max_iter: int = 25,
    tol: float = 1e-8,
    lambda_: float = 0.0,
    estimate_dispersion: bool = False,    # (0.10.0) True = quasi-Poisson SEs (Pearson dispersion);
                                           # False = dispersion 1, as glm(family = poisson)
    link: str = "log",                    # (0.11.0) "log" | "identity" | "sqrt"
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Poisson    # y: non-negative counts; (0.10.0) weights = R glm(weights=)
  .predict(x) -> np.ndarray              # expected counts
  .predict_linear(x) -> np.ndarray       # log(mu) linear predictor
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0)
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors
  .dispersion                            # (0.10.0) 1.0, or the Pearson estimate when estimate_dispersion=True
  .deviance_residuals, .pearson_residuals

NegativeBinomial(
    theta: float | None = None,           # dispersion; None = estimate from data
    estimate_theta: bool = True,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-8,                    # (0.10.0) was 1e-6; R glm.control epsilon
    lambda_: float = 0.0,
    estimate_dispersion: bool = False,    # False (default) = SEs use dispersion 1;
                                           # True = Pearson-dispersion SEs (R summary.glm(negative.binomial(theta)))
    compute_inference: bool = True,       # (0.8.0)
    confidence_level: float = 0.95,       # (0.8.0)
    theta_max_iter: int | None = None,    # (0.11.0) MASS::glm.nb theta loop: max iterations
    theta_tolerance: float | None = None, # (0.11.0) ... and tolerance (None = upstream default)
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, offset=None) -> NegativeBinomial   # no weights= (unlike Poisson/Gamma/Tweedie)
  .predict_linear(x, offset=None), .overdispersion_ratio   # (0.11.0)
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0)
  .predict(x) -> np.ndarray
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors, .theta_estimated
  .dispersion                            # 1.0 by default; the estimated Pearson dispersion when estimate_dispersion=True
  # NOTE: this .theta_estimated is the NB dispersion of a SINGLE fitted model --
  # distinct from GLMM.nb_theta (Group 6 below), which is the mixed-model equivalent.

Tweedie(
    var_power: float = 1.5,               # 0=Gaussian, 1=Poisson, 2=Gamma, 3=InvGaussian
    link_power: float | None = None,      # None = canonical link (1 - var_power)
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-8,                    # (0.10.0) was 1e-6
    lambda_: float = 0.0,
    compute_inference: bool = True,       # (0.8.0)
    confidence_level: float = 0.95,       # (0.8.0)
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Tweedie    # (0.10.0) weights = R glm(weights=)
  .predict_eta(x, offset=None)            # (0.11.0) linear predictor
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0)
  # Factory methods (alternative to __init__):
  .gaussian(with_intercept: bool = True, max_iter: int = 100, tol: float = 1e-8, lambda_: float = 0.0,
            compute_inference: bool = True, confidence_level: float = 0.95) -> Tweedie
  .gamma(with_intercept: bool = True, ...) -> Tweedie
  .inverse_gaussian(with_intercept: bool = True, ...) -> Tweedie
  # NOTE: Tweedie factory methods (.gaussian, .gamma, .inverse_gaussian) accept only
  # with_intercept= (not add_intercept=) — they have not yet been migrated to the new
  # parameter name. Use Tweedie().gaussian(with_intercept=True) not add_intercept=.
  .predict(x) -> np.ndarray
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors, .var_power_value
  # link_power (0.8.0): same kwarg ps.augment(model="tweedie", link_power=...) uses to
  # reproduce this exact fit. aic/bic are NaN unless var_power in {0.0, 1.0, 2.0, 3.0}.

Probit(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-8,                    # (0.10.0) was 1e-6
    lambda_: float = 0.0,
    compute_inference: bool = True,       # (0.8.0)
    confidence_level: float = 0.95,       # (0.8.0)
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Probit   # y: binary 0/1 (or proportions, weights = trials)
  .predict_linear(x, offset=None)        # (0.11.0)
  .predict(x) -> np.ndarray
  .predict_se(x, level=0.95, interval=\"confidence\", scale=\"response\") -> dict   # (0.10.0)
  .predict_proba(x) -> np.ndarray
  .score(x, y, threshold: float = 0.5) -> float
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors

Cloglog(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 100,
    tol: float = 1e-8,                    # (0.10.0) was 1e-6
    lambda_: float = 0.0,
    compute_inference: bool = True,       # (0.8.0)
    confidence_level: float = 0.95,       # (0.8.0)
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Cloglog   # y: binary 0/1 (or proportions, weights = trials)
  .predict_linear(x, offset=None)        # (0.11.0)
  .predict(x) -> np.ndarray
  .predict_se(x, level=0.95, interval=\"confidence\", scale=\"response\") -> dict   # (0.10.0)
  .predict_proba(x) -> np.ndarray
  .score(x, y, threshold: float = 0.5) -> float
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors

Gamma(
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    max_iter: int = 25,
    tol: float = 1e-8,
    lambda_: float = 0.0,
    compute_inference: bool = True,       # (0.8.0)
    confidence_level: float = 0.95,       # (0.8.0)
    link_power: float | None = None,      # (0.11.0) None/0 = log (default), -1 = inverse (canonical)
    error_on_non_convergence: bool = True,  # (0.11.0) False keeps the last iterate (converged=False)
    na_action: str | None = None,          # (0.11.0) see OLS
)
  .fit(x, y, weights=None, offset=None) -> Gamma      # y: strictly positive; (0.10.0) weights = R glm(weights=)
  .predict_se(x, level=0.95, interval="confidence", scale="response") -> dict   # (0.10.0)
  .predict(x) -> np.ndarray
  .predict_eta(x) -> np.ndarray          # linear predictor
  .coefficients, .intercept, .aic, .bic, .p_values, .std_errors, .converged

PenalizedGLM(
    family: str = "poisson",              # "poisson"|"binomial"|"logistic"|"negative_binomial"|"gamma"|"tweedie"
    link: str | None = None,              # None = family's canonical link
    theta: float | None = None,           # negative_binomial only; None = ML-estimated
    power: float | None = None,           # tweedie only; variance power in [1, 2], default 1.5
    threshold: float = 0.5,               # logistic only; classification threshold
    lambda_: float = 0.0,                 # uniform L2 ridge penalty (composes with priors)
    estimate_dispersion: bool = False,    # Poisson-only quasipoisson SEs; ValueError on other families
    priors: list | None = None,           # per-coefficient priors — see Priors gotcha below
    vcov_type: str = "laplace",           # "laplace" | "sandwich" | "naive"
    add_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
  .fit(x, y, offset=None) -> PenalizedGLM   # offset: array on the link scale, or None (= 0.0)
  .predict(x, offset=None) -> np.ndarray
  .predict_linear(x) -> np.ndarray
  .augment(x, y, residual_type=None) -> dict       # (0.11.0) unpenalized fits only; x without offset
  .predict_se(x, offset=None, level=0.95, interval="confidence", scale="response") -> dict   # (0.11.0)
  .partial_residuals(x, y) -> dict                  # (0.11.0) R residuals(glm, type="partial")
  .coefficients, .intercept, .family, .link
  .deviance, .null_deviance, .pseudo_r_squared, .log_likelihood, .aic, .bic
  .dispersion, .theta, .accuracy, .converged, .iterations, .n_observations
  .std_errors, .p_values, .z_values                         # None unless compute_inference=True
  .conf_interval_lower, .conf_interval_upper
  .intercept_std_error, .intercept_z_value, .intercept_p_value, .intercept_conf_interval
  .vcov, .information                    # scaled so sqrt(diag(vcov)) == std_errors (0.10.0: dispersion applied once)
  .model_info                            # (0.10.0) {"model_type": "glm", ...} -- was "penalized_glm"
  .matrix_parameters                     # list[int | None] | None — solver-internal shapes
  .has_separation, .separated_predictors, .separation_warning
  .fitted_values, .valid_rows            # row indices kept after null/non-finite drop
```

---

### Group 6 — Mixed & Augmented Models

```python
# verify: skip -- PyModel class reference (indented builder methods with type annotations are illustrative, not valid Python)
GLMM()
  # No constructor — GLMM cannot be built directly; use one of six family factories,
  # each returning a new (unfitted) GLMM. All six share these structural kwargs:
  #   add_intercept=None, with_intercept=None (deprecated), max_iter=100, tol=1e-8,
  #   random_intercept=True, random_slopes: list[int] | None = None,
  #   random_slopes_per_factor: dict | list | None = None,   # (0.8.0) per-factor random slopes
  #   theta_max: float = 1000.0                               # (0.8.0) variance-component search bound
  .gaussian(reml: bool = True, satterthwaite: bool = False, **structural_kwargs) -> GLMM   # reml=True default
  # (0.10.0) satterthwaite=True computes lmerTest's Satterthwaite denominator df at fit time
  .binomial(reml: bool = False, **structural_kwargs) -> GLMM
  .poisson(reml: bool = False, **structural_kwargs) -> GLMM
  .gamma(reml: bool = False, **structural_kwargs) -> GLMM             # (0.8.0) log link
  .tweedie(power: float = 1.5, reml: bool = False, **structural_kwargs) -> GLMM   # (0.8.0) log link
  .negative_binomial(nb_theta: float | None = None, reml: bool = False, **structural_kwargs) -> GLMM
  # (0.8.0) nb_theta=None estimates it, matching glmer.nb; log link
  .fit(x, y, group, offset=None) -> GLMM            # group: array of int/str group IDs; offset (0.8.0)
  .fit_crossed(x, y, groups, offset=None) -> GLMM   # groups: list of 1D arrays, one per factor
  .predict_fixed(x, offset=None) -> np.ndarray
  .fixed_effects, .intercept, .random_effects, .random_sd, .slopes
  .sigma, .theta, .deviance, .log_likelihood
  .n_groups, .iterations, .converged, .std_errors
  .z_values, .p_values                   # Wald inference: z = fixed_effects / std_errors
  .conf_int(level: float = 0.95) -> tuple[np.ndarray, np.ndarray]   # (lower, upper); all-NaN for invalid level
  .factors() -> list[dict]
  # (0.10.0, lmerTest / lme4-validated):
  .vcov                     # fixed-effects covariance matrix, intercept first (lme4 vcov)
  .satterthwaite_df         # np.ndarray per fixed effect, or None unless gaussian(satterthwaite=True)
  .inference(ddf="wald", level=0.95) -> dict
      # ddf: "wald" (normal reference, df None) | "satterthwaite" (t on satterthwaite_df;
      #      ValueError unless fit with satterthwaite=True)
      # keys: std_errors, statistics, df, p_values, conf_low, conf_high
  .random_effects_se        # conditional SE of each group's random-intercept BLUP (lme4 ranef(condVar=TRUE))
  .random_effects_se_matrix # SEs of all BLUPs, (n_groups, q) -- same layout as random_effects_matrix
  .model_info   # (0.8.0) {"model_type": "glmm", "family": str, "link": str}
  # lme4-validated getters (0.8.0):
  .nb_theta                 # float | None -- None for every non-negative-binomial family;
                             # distinct from NegativeBinomial.theta_estimated (Group 5 above)
  .random_cov               # random-effects covariance matrix
  .random_effects_matrix    # BLUPs, one row per group/factor level
  .random_corr              # correlation matrix derived from random_cov
  .n_random_effects, .n_factors   # n_factors == 1 for a single-factor fit(), more for fit_crossed()
  .is_reml
  # Per-factor accessors (0.8.0, crossed fits only; None for a single-factor fit or
  # an out-of-range index):
  .factor_random_cov(f) -> np.ndarray | None
  .factor_random_sd(f) -> np.ndarray | None
  .factor_random_effects_matrix(f) -> np.ndarray | None
  # (0.11.0) every factory also takes n_agq: int = 0 (lme4 nAGQ; 0 = PIRLS Laplace,
  #   glmer(nAGQ=0); 1 = joint Laplace, glmer's DEFAULT; >1 = adaptive Gauss-Hermite,
  #   scalar random intercept + single factor only). Use n_agq=1 to reproduce glmer().
  .aic, .bic, .n_parameters, .n_observations, .df_residual   # lme4 AIC/BIC/logLik df/df.residual
  .sd_random, .var_random                    # random-INTERCEPT SD / variance only
  .fitted_values, .fitted_population         # conditional vs random-effects-at-zero fits
  .residuals, .pearson_residuals             # response / Pearson (NOT divided by sigma, unlike lme4 LMM)
  .random_effects_conf_int(level=0.95) -> (lower, upper)   # (n_groups, q) BLUP intervals
  .factor_random_effects_conf_int(f, level=0.95), .factor_random_effects_se_matrix(f)

ALM(
    distribution: str = "normal",
    link: str | None = None,              # None = canonical link for the distribution
    loss: str = "likelihood",             # "likelihood" | "ols" | ...
    role_trim: float | None = None,
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    compute_inference: bool = True,
    confidence_level: float = 0.95,
    max_iter: int = 100,
    tol: float = 1e-8,
    extra_parameter: float | None = None,
)
  .fit(x, y) -> ALM
  .predict(x) -> np.ndarray
  .score(x, y) -> float
  .coefficients, .intercept, .aic, .bic, .scale
  .p_values, .std_errors, .fitted_values, .residuals, .n_observations
  # (0.11.0) greybox vcov.alm / confint.alm; None unless compute_inference=True:
  .vcov() -> np.ndarray | None             # METHOD, intercept first
  .t_statistics, .conf_interval_lower, .conf_interval_upper
  .intercept_std_error, .intercept_t_statistic, .intercept_p_value, .intercept_conf_interval
  .loss ("likelihood"|"mse"|"mae"|"ham"|"role"), .extra_parameter (None if none), .converged, .iterations
  .distribution, .link_function
  # Distribution builder methods (shortcuts — same kwargs):
  .normal(add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  .gamma(add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  .laplace(add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  .poisson(add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  .student_t(df: float = 5.0, add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  .beta(add_intercept=None, with_intercept=None, compute_inference=True) -> ALM
  # Supported distributions (25 families): "normal", "laplace", "student_t", "logistic",
  # "lognormal", "loglaplace", "gamma", "inverse_gaussian", "exponential",
  # "beta", "poisson", "negative_binomial", "binomial", "geometric", and others
```

---

### Group 7 — Dynamic & Demand Models

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
LmDynamic(
    ic: str = "aicc",                     # "aic" | "aicc" | "bic"
    distribution: str = "normal",
    lowess_span: float | None = 0.3,      # LOWESS smoothing span (0.05-1.0); None disables smoothing
    max_models: int = 4096,               # (0.10.0) was 64; every predictor subset (2^p) is a candidate,
                                           # so the default covers p <= 12
    add_intercept: bool | None = None,
    with_intercept: bool | None = None,   # deprecated
    confidence_level: float = 0.95,
    auto_span: bool = False,              # (0.11.0) choose the span (greybox lmDynamic(f = NULL))
)
  .fit(x, y) -> LmDynamic
  .predict(x) -> np.ndarray
  .score(x, y) -> float
  .coefficients, .intercept, .r_squared, .adj_r_squared, .mse, .rmse
  .fitted_values, .residuals, .dynamic_coefficients, .model_weights, .pointwise_ic
  .smoothed_weights, .n_observations
  .coefficient_at(obs_index: int, coef_index: int) -> float | None
  .coefficients_at(obs_index: int) -> np.ndarray | None
  # (0.11.0)
  .span (float | None), .span_criterion(f) -> float, .distribution
  .model_specs -> list[(included_vars, n_params)]   # one per model_weights column
  .predict_interval(x, level=0.95, interval="prediction") -> dict   # fit, se, lower, upper

Aid(
    intermittent_threshold: float = 0.3,
    detect_anomalies: bool = True,
    ic: str = "aicc",
    anomaly_alpha: float = 0.05,          # (0.11.0) anomaly-test level (greybox aid(level = 1 - alpha))
)
  .classify(y) -> AidResult              # NOTE: .classify(), not .fit()
  .summary() -> str
  .to_dict() -> dict

AidResult
  .demand_type, .distribution, .mean, .variance, .scale, .shape
  .zero_prob, .zero_proportion, .is_fractional
  .n_observations, .ic_values, .anomalies
  .is_intermittent() -> bool
  .is_regular() -> bool
  .is_new_product() -> bool
  .is_obsolete_product() -> bool
  .anomaly_counts() -> dict
  .has_stockouts() -> bool
  .summary() -> str
  .to_dict() -> dict
```

---

### Group 8 — Bootstrap

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
StationaryBootstrap(
    expected_block_length: float,         # expected block length (e.g. 10.0)
    seed: int | None = None,
)
  .sample(data: np.ndarray, length: int | None = None) -> np.ndarray    # one bootstrap sample
  .samples(data: np.ndarray, n_samples: int, length: int | None = None) -> np.ndarray  # n samples

CircularBlockBootstrap(
    block_length: int,                    # fixed block length
    seed: int | None = None,
)
  .sample(data: np.ndarray, length: int | None = None) -> np.ndarray
  .samples(data: np.ndarray, n_samples: int, length: int | None = None) -> np.ndarray

MovingBlockBootstrap(                     # (0.10.0) moving (non-circular) block bootstrap
    block_length: int,                    # fixed block length; blocks never wrap around the end
    seed: int | None = None,
)
  .sample(data: np.ndarray, length: int | None = None) -> np.ndarray
  .samples(data: np.ndarray, n_samples: int, length: int | None = None) -> np.ndarray
# (0.11.0) All three also have .sample_indices(n: int, length: int | None = None) -> np.ndarray
# (int64 positions in [0, n), same random stream as .sample, so each call advances it).
# All three expose their constructor parameters as properties (.expected_block_length or
# .block_length, and .seed), returned by .to_dict() and shown by repr() / .summary(),
# e.g. repr -> "StationaryBootstrap(expected_block_length=10.0, seed=None)". Full documentation (and the matching
# ps.bootstrap_ci(method="moving_block") / ps.model_confidence_set(bootstrap_method="moving_block")) lives in the
# polars-statistics-hypothesis-tests skill.
```

---

### GLM inference: cluster vcov, LR / score / Wald tests, profile CIs (0.11.0)

Classic GLM classes (`Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`, `Gamma`,
`Tweedie`) have `.cluster_vcov(x, y, clusters, cluster_type="hc0", cadjust=True)`
(`sandwich::vcovCL`; note: GLMs need `y`, default `"hc0"`; HC2/HC3 raise),
`.lr_test(reduced)` / `.model_lr_test()` (dicts `statistic, df, p_value`),
`.profile_confint(x, y, level=0.95, offset=None)` -> `(p+1, 2)` (`confint(glm)`),
`.score_test(x, y, x_add, offset=None)` (Rao; adds `z` per column) and
`.wald_test(C, rhs=None, vcov=None)`. `PenalizedGLM.cluster_vcov(x, y, clusters)`;
`AFT.cluster_vcov(x, time, event, clusters)` (defaults = `survreg(cluster=)`), `AFT.lr_test`.
Expressions: `ps.lr_test(y, reduced=[...], full=[...], family=...)` ->
`{statistic, df, p_value, deviance_reduced, deviance_full, dispersion, n_observations}`;
`ps.glm_score_test(y, reduced=[...], added=[...], family=...)` -> `{statistic, df, p_value, z, n_observations}`;
`ps.profile_confint(y, *x, family=..., level=0.95)` -> `{estimate, lower, upper, n_observations}`.
Families: `"binomial"` (link logit/probit/cloglog), `"poisson"`, `"gamma"`/`"tweedie"`
(`link_power`, `var_power`), `"negative_binomial"` (needs `theta`), `"gaussian"`; `weights=`, `offset=`.
`ps.wald_test(beta, vcov, contrast, rhs=None, df_residual=None)` is a plain function.

```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(0)
n = 300
firm = rng.integers(0, 30, n)
x = rng.normal(size=(n, 2))
y = rng.binomial(1, 1 / (1 + np.exp(-(0.3 + x[:, 0] - 0.5 * x[:, 1])))).astype(float)

full = ps.Logistic().fit(x, y)
reduced = ps.Logistic().fit(x[:, :1], y)
V = full.cluster_vcov(x, y, firm)                       # (3, 3), intercept first
print(full.lr_test(reduced))                            # {'statistic', 'df': 1, 'p_value'}
print(full.profile_confint(x, y))                       # (3, 2) lower/upper
print(full.wald_test(np.array([[0.0, 0.0, 1.0]]), vcov=V))     # cluster-robust Wald test of x2
print(reduced.score_test(x[:, :1], y, x[:, 1:]))        # Rao test for adding x2

df = pl.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1]})
print(df.select(ps.lr_test("y", reduced=["x1"], full=["x1", "x2"]).alias("lr")).unnest("lr"))
print(df.select(ps.profile_confint("y", "x1", "x2", family="binomial").alias("ci"))["ci"][0])
```

---

### Group 9 — Survival (AFT, Cox PH)

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
AFT(
    distribution: str = "weibull",        # "weibull"|"exponential"|"lognormal"|"loglogistic" (+ aliases, see Gotchas)
    priors: list | None = None,           # same format as PenalizedGLM's priors
    vcov_type: str = "laplace",           # "laplace" | "sandwich" | "naive"
    add_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-9,
    compute_inference: bool = True,
    confidence_level: float = 0.95,
)
  .fit(x, time, event) -> AFT            # event: right-censoring indicator (bool or 0/1)
  .predict_quantile(x, p=0.5) -> np.ndarray
  .predict_median(x) -> np.ndarray
  .predict_survival(x, t) -> np.ndarray  # S(t|x) = P(T > t | x); t required, keyword-only on the expression
  .predict_cdf(x, t) -> np.ndarray       # F(t|x) = 1 - S(t|x)
  .predict_linear(x) -> np.ndarray
  # (0.11.0) whole curves: one ROW per x row
  .survival_curve(x, times: list) -> np.ndarray   # (n_rows, n_times)
  .quantiles(x, probs: list) -> np.ndarray        # (n_rows, n_probs)
  .standardized_residuals(x, time), .cox_snell_residuals(x, time)
  .score_contributions(x, time, event) -> np.ndarray   # (n, k), order of .vcov; robust = V S'S V
  .coefficients, .intercept, .scale, .distribution
  .log_likelihood, .null_log_likelihood, .aic, .bic
  .converged, .iterations, .n_observations, .n_events, .n_censored
  .std_errors, .p_values, .z_values      # None unless compute_inference=True
  .conf_interval_lower, .conf_interval_upper
  .intercept_std_error, .intercept_z_value, .intercept_p_value, .intercept_conf_interval
  .log_scale_std_error                   # SE of log(scale); None for exponential (scale fixed at 1)
  .vcov, .information                    # scaled so sqrt(diag(vcov)) == std_errors
  .cluster_vcov(x, time, event, clusters, cluster_type="hc0", cadjust=False)  # = survreg(cluster=); "robcov" alias

CoxPH(ties="efron", ridge=0.0, max_iter=20, tol=1e-9, confidence_level=0.95, timefix=True)
  .fit(x, time, event, entry=None, weights=None, offset=None, strata=None) -> CoxPH  # no intercept
  .coefficients, .std_errors, .z_values, .p_values, .hazard_ratios, .vcov
  .conf_interval_lower, .conf_interval_upper                # log-hazard scale
  .log_likelihood, .null_log_likelihood, .df
  .lr_test, .wald_test, .score_test      # global chi-square statistics (floats, not methods)
  .lr_p_value, .wald_p_value, .score_p_value
  .concordance, .dxy, .r_squared                            # Harrell's C, rms::cph Dxy / R²
  .linear_predictors, .n_observations, .n_events, .iterations, .converged
  .predict_linear(x, offset=None), .predict_risk(x)         # uncentred x'β, exp(x'β)
  .predict_survival(x0, stratum=None) -> dict               # survfit: time, n_risk, cumhaz, surv, std_err, lower, upper
  .residuals(type="martingale")   # "deviance", "score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas"
  .robust_vcov(clusters)          # coxph(cluster = id); np.arange(n) for robust = TRUE
  .cox_zph(transform="km", terms=None) -> dict  # chisq, df, p_value, global_*, x, time, y
  .summary(), .to_dict()
  # Not exposed: rms::calibrate for Cox models (calibrate_cph).
```

**Non-parametric survival (0.11.0) lives with the hypothesis tests** but is the usual first
step before a Cox or AFT model: `ps.kaplan_meier(time, event, conf_type="log", conf_level=0.95)`
(R `survfit`; a struct of parallel list fields `time, n_risk, n_event, n_censor, survival,
std_err, ci_lower, ci_upper`, a scalar `n`, and the list `std_err_log`; `conf_type` is `"log"`,
`"log-log"` or `"plain"`) and `ps.log_rank(time, event, group)` (R `survdiff`: `statistic`, `df`,
`p_value` and per-group lists `groups`, `n`, `observed`, `expected`). `event` is boolean or 1/0.
Both work in `select`, `group_by().agg()` and `over`. See Example 21 and the
polars-statistics-hypothesis-tests skill.

---

### Group 10 — Ordinal, multinomial, GLS and mediation (0.14.0)

```python
# verify: skip -- PyModel class reference (constructor type annotations and indented method chaining are illustrative, not valid Python)
# Outcomes: y numeric (sorted distinct values = levels) or string labels (sorted, or levels=[...] order,
# lowest first); for labels .levels are codes 0..k-1 and .labels the strings.
Ordinal(link="logistic", penalty=0.0, max_iter=100, tol=1e-10, confidence_level=0.95)
  # link: "logistic" (proportional odds) | "probit" | "loglog" | "cloglog" | "cauchit"  (rms::orm family)
  .fit(x, y, weights=None, offset=None, levels=None) -> Ordinal   # x has NO intercept column
  # rms::orm sign: P(Y >= y_{j+1}) = F(alpha_j + x'b); + coef = higher levels.
  # MASS::polr: same coefficients, zeta = .thresholds = -.intercepts
  .levels, .labels, .counts, .intercepts, .thresholds, .intercept_std_errors, .link
  .coefficients, .std_errors, .z_values, .p_values, .conf_interval_lower, .conf_interval_upper
  .vcov (intercepts first), .vcov_slopes, .vcov_sandwich(), .score_contributions()
  .log_likelihood, .null_log_likelihood, .penalized_log_likelihood, .lr_chisq, .lr_df,
  .effective_df, .effective_df_diagonal, .lr_p_value, .aic, .iterations, .converged
  .cluster_vcov(clusters, type="robcov", cadjust=True)  # rms::robcov; "hc0".."hc3" generic sandwich
  .proportional_odds_test(columns=None) -> dict  # statistic, df, p_value (score test)
  Ordinal.xmean_ordinaly(x_col, y, cr=True) -> dict   # rms::plot.xmean.ordinaly numbers
  .predict_proba(x) (n, k), .predict_exceedance(x) (n, k-1), .predict(x), .predict_linear(x)
  .predict_mean(x), .predict_mean_with_se(x) -> (mean, se)     # rms::Mean.orm
  .predict_quantile(x, q=0.5, method="interpolated"|"discrete")  # rms::Quantile.orm
  .predict_quantile_ci(x, q=0.5, method=..., confidence_level=None) -> dict(estimate, lower, upper)

ContinuationRatio(cohort_specific=None, confidence_level=0.95)   # rms::cr.setup + lrm, >= 3 levels
  .fit(x, y, weights=None, levels=None)
  .terms  # ["Intercept", "cohort=y>=2", ..., "x1", ..., "x1:cohort=y>=2", ...]
  .levels, .labels, .coefficients, .std_errors, .z_values, .p_values,
  .conf_interval_lower/_upper, .vcov, .log_likelihood, .aic, .iterations, .converged
  .predict_conditional(x) (n, k-1), .predict_proba(x) (n, k), .predict(x)
  ContinuationRatio.cr_setup(y) -> dict    # y, cohort, subs, reps, levels

MultinomialLogistic(C=1.0, l1_ratio=0.0, with_intercept=True, max_iter=100, tol=1e-8)
  # sklearn objective; C=float("inf") = unpenalized MLE (nnet::multinom). NO standard errors.
  .fit(x, y, weights=None, levels=None)
  .classes, .labels, .coefficients (1 x p for 2 classes, K x p otherwise), .intercepts
  .log_likelihood, .objective, .iterations, .converged, .n_observations
  .predict_proba(x), .decision_function(x), .predict(x), .score(x, y)   # score = accuracy

GLS(correlation="independent", nugget=False, variance="constant", method="reml",
    with_intercept=True, confidence_level=0.95, max_iter=500)                # nlme::gls
  # correlation: "independent" | "compound_symmetry" | "ar1" (integer time) | "car1" |
  #              "exponential" | "gaussian" | "linear" | "spherical" (nugget=True ok) | "unstructured"
  # variance: "constant" | "ident" (strata) | "power" (|v|^d) | "exponential" (exp(d v))
  .fit(x, y, groups, time=None, variance_covariate=None)   # time default: position within group
  .coefficients, .std_errors, .t_values, .p_values (N - p df), .conf_interval_lower/_upper, .vcov
  .sigma, .log_likelihood, .aic, .bic, .n_params, .df_residual, .n_groups, .n_observations,
  .iterations, .converged
  .correlation_params, .variance_params, .var_cov_intervals() -> dict | None
  .residuals(type="normalized"|"pearson"|"response"), .fitted_values
  .predict(x), .predict_with_se(x) -> (mean, se), .variogram(time=None, type=..., nint=20)

Mediation(method="bootstrap", boot_ci="percentile", n_sims=1000, seed=42,
          confidence_level=0.95, treat_value=1.0, control_value=0.0)   # mediation::mediate (lm)
  # method: "bootstrap" | "sobel" | "quasi_bayesian"; boot_ci: "percentile" | "bca"
  .fit(y, m, x, covariates=None)          # covariates: (n, k) array
  .acme, .ade, .total, .prop_mediated, .a, .b, .c_prime, .r_squared_mediator, .r_squared_outcome
  .method, .boot_ci, .n_sims, .n_observations
  .effects() -> {"acme": {estimate, std_error, statistic, p_value, ci_lower, ci_upper}, ...}
```

**Expressions (0.14.0).** Same models per group / `.over()`; rows with a null in a used column
are dropped. The outcome of the ordinal / multi-class expressions may be numeric, `pl.String`
(lexicographic order) or `pl.Enum` (category order — use this for "low" < "medium" < "high").

```python
# verify: skip -- expression API reference (y, *x are column-name placeholders, not runnable Python; ps not imported)
ps.ordinal(y, *x, weights=None, offset=None, cluster=None, link="logistic", penalty=0.0,
           max_iter=100, tol=1e-10)
# -> Struct{labels, levels, counts, intercepts, thresholds, intercept_std_errors, coefficients,
#           std_errors, z_values, p_values, robust_std_errors, log_likelihood, null_log_likelihood,
#           lr_chisq, lr_df, lr_p_value, aic, n_observations, iterations, converged}
# cluster= -> z/p use rms::robcov SEs; robust_std_errors (intercepts first) is [] without it
ps.ordinal_summary(y, *x, weights=, offset=, cluster=, link=, penalty=, conf_level=0.95,
                   max_iter=, tol=)   # 7-field tidy rows: "y>=<label>" (intercepts) then x1..xp
ps.ordinal_predict(y, *x, type="mean"|"lp"|"quantile", q=0.5,
                   quantile_method="interpolated"|"discrete", weights=, offset=, link=, penalty=,
                   conf_level=0.95, max_iter=, tol=, name="ordinal_predict")
# -> {name}_prediction, _lower, _upper (lp: bounds NaN); offset is NOT applied to predictions
ps.ordinal_predict_proba(y, *x, weights=, offset=, link=, penalty=, max_iter=, tol=,
                         name="ordinal_proba")    # -> {name}_class: str, {name}_probabilities
ps.ordinal_po_test(y, *x, columns=None, weights=, offset=, link=, max_iter=, tol=)
# -> {statistic, df = len(columns) * (k - 2), p_value}; columns = 0-based predictor positions
ps.continuation_ratio(y, *x, weights=None, cohort_specific=None)   # cohort_specific: positions
# -> Struct{labels, terms, levels, coefficients, std_errors, z_values, p_values, log_likelihood,
#           aic, n_observations, iterations, converged}
ps.continuation_ratio_summary(y, *x, weights=None, cohort_specific=None, conf_level=0.95)
ps.continuation_ratio_predict(y, *x, type="prob"|"conditional", weights=, cohort_specific=,
                              name="continuation_ratio_predict")   # -> {name}_class, _probabilities
ps.multinomial_logistic(y, *x, weights=None, C=1.0, l1_ratio=0.0, with_intercept=True,
                        max_iter=100, tol=1e-8)
# -> Struct{classes, class_values, coefficients: List[List[f64]], intercepts, log_likelihood,
#           objective, accuracy, n_observations, iterations, converged}
ps.multinomial_logistic_predict(y, *x, <same kwargs>, name="multinomial_predict")
# -> {name}_class, {name}_probabilities (classes order)
ps.gls(y, *x, group=, time=None, correlation="independent", nugget=False, variance="constant",
       variance_covariate=None, method="reml", with_intercept=True, conf_level=0.95, max_iter=500)
# group= is REQUIRED and keyword-only. gls_summary: 7-field tidy rows (intercept, x1..xp);
# gls_predict(..., name="gls_predict"): mean with t-based confidence limits
ps.mediate(y, m, x, *covariates, method="bootstrap", boot_ci="percentile", n_sims=1000, seed=42,
           conf_level=0.95, treat_value=1.0, control_value=0.0)
# -> Struct{acme, acme_std_error, acme_statistic, acme_p_value, acme_ci_lower, acme_ci_upper,
#           (same for ade, total, prop_mediated), a, b, c_prime, r_squared_mediator,
#           r_squared_outcome, n_observations, n_sims}
ps.mediate_summary(y, m, x, *covariates, ...)   # tidy rows acme, ade, total, prop_mediated
```

**Choosing a model for these outcomes (0.14.0).**

| Outcome / design | Use | R equivalent |
|---|---|---|
| Ordered categories (grades, Likert, severity), or a skewed continuous `y` you don't want to transform | `Ordinal` / `ps.ordinal` (`link="logistic"`); check `ordinal_po_test` | `rms::orm`, `MASS::polr` |
| Ordered, proportional odds rejected for some predictors | `ContinuationRatio(cohort_specific=[...])` / `ps.continuation_ratio`; or another `link=` | `rms::cr.setup` + `lrm` |
| Ordered stages reached in sequence ("did the patient progress past stage j?") | `ContinuationRatio` | `cr.setup` + `lrm` |
| Unordered classes (product chosen, species) | `MultinomialLogistic(C=float("inf"))` / `ps.multinomial_logistic(C=float("inf"))` for the MLE; no SEs | `nnet::multinom` |
| Repeated measures, correlated within subject; population-average effects | `GLS` / `ps.gls(group=, time=, correlation=)` | `nlme::gls` |
| Repeated measures with subject-specific effects, or a non-Gaussian outcome | `GLMM` (Group 6) | `lme4::lmer` / `glmer` |
| How much of a treatment effect runs through a mediator (continuous `m`, `y`) | `Mediation` / `ps.mediate` | `mediation::mediate` (lm) |

Binary outcomes stay with `Logistic` (a two-level `Ordinal` reproduces it: same coefficients,
`intercepts[0]` = the logistic intercept, `thresholds[0]` its negative). Picking a GLS correlation: `"compound_symmetry"` for exchangeable
within-subject correlation, `"ar1"` (equally spaced integer times) or `"car1"` (irregular times)
when correlation decays with lag, `"unstructured"` for few fixed visits; compare structures by
`aic` with the same fixed effects and `method="reml"`.

---

### Group 11 — Regression splines, Terms, Box-Cox and areg (0.14.0)

```python
# verify: skip -- signature reference (not runnable as-is)
ps.rcs(x, n_knots=5, *, knots=None, norm=2, fractied=0.05)   # struct x, x', x'' ... (rms::rcs)
ps.rcs_knots(x, n_knots=5)            # List(Float64) per group, Hmisc::rcspline.eval(knots.only=TRUE)
ps.rcs_restate(knots, coefficients, intercept=0.0)  # dict: intercept, linear, knots, cubic
ps.lsp(x, knots)                      # struct x, x', ... : x and hinges (x - t)+ (rms::lsp)
ps.bspline(x, n_knots=5, degree=3, *, knots=None, knot_placement="uniform",
           extrapolation="constant", include_bias=True)  # struct x_sp_0 ... (sklearn SplineTransformer)
ps.bspline_knots(x, n_knots=5, knot_placement="uniform")
# formula terms in every *_formula builder: rcs(x, 4), rcs(x, c(1, 2, 3)), lsp(x, c(1, 2)),
# bs(x, 5, 3) (bias column dropped by default); knots are placed per group in group_by/over
# (0.15.0) interactions rcs(x, 4) * z, rcs(x, 4):z, rcs(x, 4) * rcs(z, 3), rms rcs(x, 4) %ia% rcs(z, 3);
# categorical cat(g, c(1, 2, 3)) / cat(g, c("a", "b")) -> columns g=2, g=3 (first level = reference)
ps.terms("y ~ rcs(age, 4) + sex")     # == ps.Terms.from_formula(...)
  .names, .column_names, .exprs, .nonlinear, ["age"].columns, ["age"].nonlinear_columns
  .anova_kwargs()                      # terms=/term_names= for ps.anova_table (one row per term)
  .rms_kwargs()                        # term structure for wald_anova / fastbw (0.15.0)
  .design(df), .to_dicts()
# rms term tests (0.15.0): formula with a response; model="ols" | "logistic"
ps.wald_anova(formula, *, model="ols", test="F")  # rms::anova rows: label, kind, term, df,
  # chi_square, f_statistic, p_value, partial_ss (lists); df_residual, error_ss, error_ms, n_observations
ps.fastbw(formula, *, model="ols", rule="aic"|"p", type="residual"|"individual", sls=0.05,
          aics=0.0, k_aic=2.0)          # deleted, chi_square, ..., aic (lists), kept, coefficients
ps.wald_anova_from_fit(beta, vcov, terms, *, n_intercepts=1, df_residual=None, sigma2=None)  # pl.DataFrame
ps.fastbw_from_fit(beta, vcov, terms, *, n_intercepts=1, rule="aic", ...)  # dict: deleted (DataFrame), kept,
  # coefficients, vcov (any fit: robust / cluster / bootstrap covariance, ordinal with k - 1 intercepts)
# rms effects (0.15.0): fit OLS / logistic per group; predictors = linear, rcs(), lsp(), cat() main effects
ps.rms_summary(formula, *, model="ols", level=0.95)   # summary.rms: predictor, low, high, diff, low_level,
  # high_level, effect, se, lower, upper, ratio, ratio_lower, ratio_upper (odds ratios; logistic only)
ps.rms_contrast(formula, a={"age": 60}, b={"age": 45}, *, a2=None, b2=None, model="ols", level=0.95)
  # contrast.rms: estimate, se, lower, upper, statistic, p_value (double contrast with a2 / b2)
ps.rms_predict(formula, "age", *, values=None, model="ols", level=0.95, simultaneous=False)
  # Predict: value, level, estimate, se, lower, upper (lists), critical — linear-predictor scale
ps.rms_nomogram(formula, *, model="logistic", fun=None|"plogis"|"exp", values=None, maxscale=100, nint=10)
  # nomogram (main effects only), long form: axis, value, level, xbeta, points (lists); scale, intercept,
  # total_points, lp_at, lp_points, fun_at, fun_points
ps.rms_nomogram_from_fit(beta, terms, data, *, linear_predictors=None, fun=None, ...)  # dict: axes (DataFrame), ...
ps.terms(formula).with_knots(train)   # freeze data-driven spline knots (new rows, one knot set per model)
# rms penalized models (0.15.0): penalty scaled by column variance; categorical shrunk to its mean effect
ps.rms_penalized(formula, *, model="ols"|"logistic", simple=0.0, nonlinear=None, interaction=None,
                 nonlinear_interaction=None)  # coefficients, se, se_sandwich (intercept first, design
  # order), term, effective_df_term, effective_df, lr_chi_square, aic, r_squared, sigma
ps.pentrace(formula, simple=[0, 2], *, nonlinear=[0, 4, 16], interaction=None, nonlinear_interaction=None,
            model="ols", criterion="aic_c"|"aic"|"bic")  # grid lists simple, nonlinear, ..., df,
  # lr_chi_square, aic, bic, aic_c; best (0-based), best_coefficients
# rms validation (0.15.0): method="boot"|"crossvalidation"|".632", B, seed, indices= (replay rows), perm=
ps.rms_validate(formula, *, model="ols"|"logistic", method="boot", B=40)  # index, original, training,
  # test, optimism, corrected, n (lists); failed
ps.rms_calibrate(formula, *, model, predy=None, method="boot", B=40)  # predy, calibrated_orig,
  # calibrated_corrected, optimism, n; mean_abs_error, mean_squared_error, quantile90_abs_error
ps.rms_calibrate_cph(time, event, "~ x1 + x2", *, u, m=50, cuts=None, B=40)  # calibrate.cph KM: per group
  # mean_predicted, km, km_corrected, std_err, index_orig, training, test, optimism, corrected, n
ps.rms_bootcov(formula, *, model, B=200, seed=1, cluster=None, level=0.95)  # coefficients, boot_mean,
  # se, lower, upper, vcov (rows); feed vcov to wald_anova_from_fit
ps.box_cox(y, *x, lambdas=None, add_intercept=True, conf_level=0.95)
  # struct lambda, max_log_likelihood, ci_lower, ci_upper, lambdas[], log_likelihood[], n_observations
ps.box_cox_transform(y, lambda_), ps.box_cox_inverse(z, lambda_)
ps.smearing_estimate(lp, residuals, transform="log"|"box_cox"|"sqrt"|"identity", *, lambda_=0.0,
                     statistic="mean"|"median"|"quantile"|"fitted", q=0.5)
ps.areg(y, *x, nk=4, x_types=None, y_type="s")   # struct r_squared, mad, med, x/y_coefficients ...
Areg(nk=4, x_types=None, y_type="s").fit(X, y)    # Hmisc::areg; types "s" spline, "l" linear, "c" categorical
  .r_squared, .transformed_y, .transformed_x, .linear_predictors, .residuals, .y_knots, .x_bases()
  .transform_y(y), .predict(X), .inverse_y(t), .bootstrap(indices=None, n_boot=100, seed=42)
```

### Regression Expression — Core Fit

All fit expressions return a Polars Struct containing regression results. Use inside `group_by(...).agg(...)` for per-group fitting, or `.select(...)` for whole-frame.

```python
# verify: skip -- expression API reference (y, *x are column-name placeholders, not runnable Python; ps not imported)
# Linear
ps.ols(y, *x, add_intercept=None, with_intercept=None, solve_method=None, alias_tolerance=1e-7)
ps.ridge(y, *x, lambda_=1.0, add_intercept=None, with_intercept=None, solve_method=None, lambda_scaling="raw")
ps.elastic_net(y, *x, lambda_=1.0, alpha=0.5, add_intercept=None, with_intercept=None, lambda_scaling="raw", max_iter=None, tol=None)
ps.lasso(y, *x, lambda_=1.0, add_intercept=None, with_intercept=None, lambda_scaling="raw", max_iter=None, tol=None)       # elastic_net(alpha=1.0)
# (0.11.0) lambda_scaling="glmnet" puts lambda_ on glmnet's scale (standardize=FALSE); max_iter/tol None =
# engine default (NOT the ElasticNet class's 1000 / 1e-4); same kwargs on the _summary / _predict variants
ps.wls(y, weights, *x, add_intercept=None, with_intercept=None, solve_method=None, alias_tolerance=1e-7)  # weights BEFORE *x
ps.rls(y, *x, forgetting_factor=0.99, add_intercept=None, with_intercept=None, initial_p_diagonal=1e6)
ps.expanding_ols(y, *x, add_intercept=None, with_intercept=None)             # rls(forgetting_factor=1.0)
ps.bls(y, *x, lower_bound=None, upper_bound=None, add_intercept=None, with_intercept=None)
ps.nnls(y, *x, add_intercept=None, with_intercept=None)                      # bls(lower_bound=0.0)
ps.quantile(y, *x, tau=0.5, add_intercept=None, with_intercept=None, alpha=0.0)   # (0.10.0) alpha = L1 penalty
ps.pls(y, *x, n_components=2, add_intercept=None, with_intercept=None, tol=1e-6, scale=True)
ps.huber(y, *x, epsilon=1.35, alpha=0.0001, add_intercept=None, with_intercept=None, max_iter=100, tol=1e-5, scale="mad")  # (0.10.0) scale="joint"
ps.isotonic(y, x, increasing=True)      # NOTE: single x column (not *x)

# GLMs
ps.logistic(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.logistic_regression(y, *x, penalty="l2", C=1.0, threshold=0.5, add_intercept=None, with_intercept=None, max_iter=100, tol=1e-8, compute_inference=False, confidence_level=0.95)
# (0.11.0) trailing fields std_errors, z_values, p_values, conf_interval_lower/upper (slope lists),
# intercept_std_error, intercept_p_value -- empty/NaN unless compute_inference=True
ps.poisson(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.negative_binomial(y, *x, theta=None, lambda_=0.0, add_intercept=None, with_intercept=None, estimate_dispersion=False)
ps.tweedie(y, *x, var_power=1.5, lambda_=0.0, add_intercept=None, with_intercept=None, link_power=None)   # link_power (0.11.0): None = canonical 1 - var_power
ps.gamma(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None, link_power=0.0)   # (0.11.0) = tweedie(var_power=2), log link default; + gamma_summary, gamma_predict
ps.probit(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.cloglog(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.penalized_glm(y, *x, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, offset=None, add_intercept=True, max_iter=100, tol=1e-8)
ps.alm(y, *x, distribution="normal", link=None, loss="likelihood", role_trim=None, extra_parameter=None, add_intercept=None, with_intercept=None)

# Survival
ps.aft(time, event, *x, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9)
ps.coxph(time, event, *x, entry=None, weights=None, offset=None, strata=None, cluster=None, ties="efron", ridge=0.0, max_iter=20, tol=1e-9, timefix=True)
ps.cox_zph(time, event, *x, transform="km", entry=None, weights=None, offset=None, strata=None, ties="efron", ridge=0.0, max_iter=20, tol=1e-9, timefix=True)

# Dynamic / Demand
ps.lm_dynamic(y, *x, ic="aicc", distribution="normal", lowess_span=0.3, max_models=4096, add_intercept=None, with_intercept=None)
ps.aid(y, intermittent_threshold=0.3, detect_anomalies=True)
ps.aid_anomalies(y, intermittent_threshold=0.3)
```

**OLS output struct fields:** `intercept, coefficients, r_squared, adj_r_squared, mse, rmse, f_statistic, f_pvalue, aic, bic, n_observations`

**`ps.quantile` output struct fields:** `intercept, coefficients, tau, pseudo_r_squared, check_loss, n_observations`. `alpha=` (0.10.0) is the L1 penalty of scikit-learn's `QuantileRegressor`; since 0.11.0 `ps.quantile_summary`/`ps.quantile_predict` take it too (standard errors and intervals need `alpha=0`).

**`ps.penalized_glm` output struct fields:** `intercept, coefficients, deviance, null_deviance, pseudo_r_squared, log_likelihood, aic, bic, dispersion, theta, accuracy, has_separation, iterations, converged, n_observations` (15 fields; confirmed via live `df.select(...).schema`).

**`ps.aft` output struct fields:** `intercept, coefficients, scale, log_likelihood, null_log_likelihood, aic, bic, iterations, converged, n_observations, n_events, n_censored` (12 fields; confirmed via live `df.select(...).schema`).

**`alias_tolerance` (0.8.0, `ols`/`wls` and every `_summary`/`_predict`/`_formula*` variant above):**
R `lm`'s configurable rank-deficiency tolerance (`anofox_regression::utils::LM_ALIAS_TOLERANCE`,
default `1e-7`). A later column that is a linear combination of the intercept and earlier
kept columns within this tolerance is aliased (`NaN` coefficient, excluded from
`rank`/`n_parameters`) — a **tighter** tolerance (smaller value) aliases more columns, a
**looser** tolerance (larger value) keeps more. The default reproduces pre-0.8.0 behaviour
exactly. See the aliasing Gotcha below.

---

### Regression Expressions — Summary (Tidy Coefficients)

All `*_summary` variants return `List[Struct]` with fields: `{term, estimate, std_error, statistic, p_value}`. Tidy: `.explode(col).unnest(col)`.

```python
# verify: skip -- expression API reference (y, *x are column-name placeholders, not runnable Python; ps not imported)
ps.ols_summary(y, *x, add_intercept=None, with_intercept=None, solve_method=None, hc_type=None, alias_tolerance=1e-7)
# hc_type: "hc0" | "hc1" | "hc2" | "hc3" | None (homoskedastic)

ps.ridge_summary(y, *x, lambda_=1.0, add_intercept=None, with_intercept=None, solve_method=None, lambda_scaling="raw")
ps.elastic_net_summary(y, *x, lambda_=1.0, alpha=0.5, add_intercept=None, with_intercept=None, lambda_scaling="raw", max_iter=None, tol=None)
ps.lasso_summary(y, *x, lambda_=1.0, add_intercept=None, with_intercept=None)
ps.wls_summary(y, weights, *x, add_intercept=None, with_intercept=None, solve_method=None, alias_tolerance=1e-7)
ps.rls_summary(y, *x, forgetting_factor=0.99, add_intercept=None, with_intercept=None, initial_p_diagonal=1e6)
ps.bls_summary(y, *x, lower_bound=None, upper_bound=None, add_intercept=None, with_intercept=None)
ps.quantile_summary(y, *x, tau=0.5, add_intercept=None, with_intercept=None, alpha=0.0, se=None, n_boot=200, seed=0)   # alpha, se (0.11.0)
# Note: quantile_summary std_error/statistic/p_value are NaN unless se="iid"|"nid"|"boot" (quantreg summary.rq; needs alpha=0)
ps.quantile_process(y, *x, taus=(0.1, 0.25, 0.5, 0.75, 0.9), add_intercept=None, with_intercept=None, se=None, level=0.95, n_boot=200, seed=0)   # (0.11.0)
# -> List[Struct{tau, term, estimate, std_error, statistic, p_value, conf_low, conf_high}], one row per (tau, term)

ps.logistic_summary(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.poisson_summary(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.negative_binomial_summary(y, *x, theta=None, lambda_=0.0, add_intercept=None, with_intercept=None, estimate_dispersion=False)
ps.tweedie_summary(y, *x, var_power=1.5, lambda_=0.0, add_intercept=None, with_intercept=None, link_power=None)   # link_power (0.11.0)
ps.gamma_summary(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None, link_power=0.0)   # (0.11.0)
ps.probit_summary(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.cloglog_summary(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.alm_summary(y, *x, distribution="normal", add_intercept=None, with_intercept=None)

ps.penalized_glm_summary(y, *x, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, vcov_type="laplace", conf_level=0.95, offset=None, add_intercept=True, max_iter=100, tol=1e-8)
ps.aft_summary(time, event, *x, distribution="weibull", priors=None, vcov_type="laplace", conf_level=0.95, add_intercept=True, max_iter=100, tol=1e-9, cluster=None)
ps.coxph_summary(time, event, *x, entry=None, weights=None, offset=None, strata=None, cluster=None, ties="efron", ridge=0.0, conf_level=0.95, max_iter=20, tol=1e-9, timefix=True)
```

**`ps.penalized_glm_summary` / `ps.aft_summary` return a widened 7-field schema** —
`List[Struct{term, estimate, std_error, statistic, p_value, ci_lower, ci_upper}]` — unlike
every other `*_summary` expression above, which share the 5-field
`{term, estimate, std_error, statistic, p_value}` schema (the shared `summary_output_dtype` and
every other `*_summary` expression are unchanged). The `intercept` row is read directly from the
upstream engine's own intercept inference, never recomputed locally. For `aft_summary`, rows are
`intercept` (when `add_intercept=True`), `x1..xp`, then `log_scale` (omitted for
`distribution="exponential"`, whose scale is fixed at 1 and not estimated).

---

### Regression Expressions — Predict (Per-row)

All `*_predict` variants return per-row struct: `{<prefix>_prediction, <prefix>_lower, <prefix>_upper}`. Use `.over("group")` for per-group predictions back to the original DataFrame.

**Common kwargs for predict expressions:**

| kwarg | type | default | description |
|-------|------|---------|-------------|
| `add_intercept` | bool | True | include intercept |
| `interval` | str\|None | None | `None` \| `"confidence"` \| `"prediction"` |
| `level` | float | 0.95 | CI level |
| `null_policy` | str | `"drop"` | `"drop"` \| `"drop_y_zero_x"` |
| `name` | str\|None | None | output prefix (default = model name) |
| `se` | bool | False | (0.10.0) append a trailing `<prefix>_se` field — `ols_predict`, `wls_predict`, `logistic_predict`, `poisson_predict`, `tweedie_predict`, `probit_predict`, `cloglog_predict`, (0.11.0) `negative_binomial_predict`, `gamma_predict` only |

**`se=True` (0.10.0):** the struct becomes `{<prefix>_prediction, <prefix>_lower, <prefix>_upper,
<prefix>_se}` — e.g. `ols_se`, or `m_se` with `name="m"`. It is the standard error of the fitted
mean: `predict.lm(se.fit = TRUE)` for OLS/WLS and the response-scale (delta-method)
`predict.glm(se.fit = TRUE, type = "response")` for the GLMs, equal to the PyModel
`predict_se(x)["se_fit"]`. The default (`se=False`) schema is unchanged.

```python
# verify: skip -- expression API reference (y, *x are column-name placeholders, not runnable Python; ps not imported)
ps.ols_predict(y, *x, add_intercept=True, solve_method=None, interval=None, level=0.95, null_policy="drop", name=None, alias_tolerance=1e-7, se=False)
ps.ridge_predict(y, *x, lambda_=1.0, add_intercept=True, solve_method=None, interval=None, level=0.95, null_policy="drop", name=None, lambda_scaling="raw")
ps.elastic_net_predict(y, *x, lambda_=1.0, alpha=0.5, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, lambda_scaling="raw", max_iter=None, tol=None)
ps.lasso_predict(y, *x, lambda_=1.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.wls_predict(y, weights, *x, add_intercept=True, solve_method=None, interval=None, level=0.95, null_policy="drop", name=None, alias_tolerance=1e-7, se=False)
ps.rls_predict(y, *x, forgetting_factor=0.99, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, initial_p_diagonal=1e6)
ps.bls_predict(y, *x, lower_bound=None, upper_bound=None, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.nnls_predict(y, *x, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.quantile_predict(y, *x, tau=0.5, add_intercept=True, null_policy="drop", name=None, alpha=0.0, interval=None, level=0.95, se="nid", n_boot=200, seed=0)   # alpha, interval (0.11.0)
# Note: quantile_predict lower/upper are NaN unless interval="confidence" (quantreg predict.rq; no "prediction")
ps.isotonic_predict(y, x, increasing=True, null_policy="drop", name=None)   # single x; no intervals

ps.logistic_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False)
ps.poisson_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False)
ps.negative_binomial_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, estimate_dispersion=False, se=False)   # se (0.11.0)
# Note: negative_binomial_predict does not expose theta= (unlike negative_binomial fit which
# accepts theta=). The predict variant estimates theta internally from the data.
ps.tweedie_predict(y, *x, var_power=1.5, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False, link_power=None)
ps.gamma_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False, link_power=0.0)   # (0.11.0) prefix "gamma"
ps.probit_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False)
ps.cloglog_predict(y, *x, lambda_=0.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None, se=False)
ps.alm_predict(y, *x, distribution="normal", add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)

ps.penalized_glm_predict(y, *x, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, offset=None, add_intercept=True, max_iter=100, tol=1e-8, predict_type="response", null_policy="drop", name=None, interval=None, level=0.95, vcov_type="laplace")
# (0.11.0) interval="confidence" fills lower/upper (Wald, vcov_type covariance); otherwise NaN
# Note: predict_type="response" applies the family's inverse link (+ offset); predict_type="link"
# returns the linear predictor + offset directly (a response-scale interval is the link-scale
# interval mapped through the inverse link). A null offset always yields a NaN prediction,
# regardless of null_policy.

ps.aft_predict_quantile(time, event, *x, p=0.5, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_predict_median(time, event, *x, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_predict_survival(time, event, *x, t, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_predict_cdf(time, event, *x, t, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_predict_survival_curve(time, event, *x, times, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)  # List[f64] per row
ps.aft_predict_quantiles(time, event, *x, probs, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)    # List[f64] per row
ps.coxph_predict(time, event, *x, type="lp", t=None, entry=None, weights=None, offset=None, strata=None, ties="efron", ridge=0.0, conf_level=0.95, max_iter=20, tol=1e-9, timefix=True, name=None)
# coxph_predict: type "lp" (uncentred x'β + offset), "risk" (exp(lp)) or "survival" (S(t|x), t required,
# with log-scale CIs); rows with null time/event are still predicted. Default prefix "coxph_predict".
# Note: t= is keyword-only and required for aft_predict_survival/_cdf (must be finite and > 0).
# lower/upper are always NaN (no interval-prediction method upstream). Default output prefix is
# the function name (e.g. "aft_predict_quantile"), not "aft".

ps.lm_dynamic_predict(y, *x, ic="aicc", distribution="normal", lowess_span=0.3, max_models=4096, add_intercept=True, null_policy="drop", name=None, interval=None, level=0.95)
# Note: lm_dynamic_predict lower/upper are NaN unless (0.11.0) interval="confidence"|"prediction"
# (= LmDynamic.predict_interval)
```

`null_policy` values:
- `"drop"` — drop rows with any nulls for fitting; NaN predictions for null rows
- `"drop_y_zero_x"` — drop null-target rows for fitting, zero-fill null features, predict on all rows

---

### Regression Expressions — Model Comparison & Specification Tests (0.10.0)

Scalar expressions (one struct per frame or per `group_by` group). Rows with a null or
non-finite value in any used column are dropped.

```python
# verify: skip -- expression API reference (y, *x are column-name placeholders, not runnable Python; ps not imported)
ps.nested_f_test(y, reduced=[...], full=[...], add_intercept=None, with_intercept=None)
# (0.11.0) reduced=[0, 2] (ints) = positions in full -> nested by construction; bad index raises
# R anova(lm(y ~ reduced), lm(y ~ full)); reduced/full are lists of columns (reduced=[] = intercept-only)
# -> Struct{f_statistic, df1, df2, p_value, rss_reduced, rss_full,
#           adj_r_squared_reduced, adj_r_squared_full, n_observations}
# reduced not nested in full -> f_statistic NaN, df1/df2 null

ps.anova_table(y, *x, anova_type="I", terms=None, term_names=None, add_intercept=None, with_intercept=None, rank_tolerance=1e-10)
# anova_type "I" = sequential, R anova(lm); "II" = partial, car::Anova(type = 2)
# terms: list of column-index groups, e.g. [[0], [1, 2], [3]] to test dummy columns of a factor jointly;
# term_names names those groups (default: the column names without terms=, "term0", "term1", ... with terms=)
# -> Struct{term: List[str], df: List[u32], sum_sq, mean_sq, f_statistic, p_value: List[f64],
#           residual_df, residual_sum_sq, residual_mean_sq, n_observations}
# an aliased term gets df 0 and NaN f_statistic/p_value

ps.breusch_pagan(y, *x, studentize=True, add_intercept=None, with_intercept=None, z=None)
# (0.11.0) z=[cols]: custom auxiliary regressors, bptest(lm(y ~ x), varformula = ~ z)
# lmtest::bptest(lm(y ~ x)); studentize=False = the original (Gaussian) Breusch-Pagan test
ps.white_test(y, *x, add_intercept=None, with_intercept=None)
# studentized BP with x, squares and pairwise cross-products as auxiliary regressors
# both -> Struct{statistic, df, p_value}

ps.detect_separation(y, *x, add_intercept=None, with_intercept=None)
# exact LP check (Konis 2007, R detectseparation) that a logistic MLE exists;
# also finds separation by a COMBINATION of predictors, which ps.check_binary_separation misses
# -> Struct{separated: bool, infinite: List[f64], direction: List[f64]}
# infinite: per coefficient (intercept first), +-inf if it diverges, 0.0 otherwise;
# direction: the separating direction (all zeros when not separated)
```

---

### Regression Expressions — Formula-Based

All formula expressions parse R-style formula strings and construct the corresponding Polars expression. They are convenience wrappers around the base expressions.

**Formula fit variants:**

```python
# verify: skip -- formula expression reference (formula: str uses type annotation syntax, not runnable Python)
ps.ols_formula(formula: str, add_intercept=None, with_intercept=None, solve_method=None, alias_tolerance=1e-7)
ps.ridge_formula(formula: str, lambda_=1.0, add_intercept=None, with_intercept=None, solve_method=None)
ps.elastic_net_formula(formula: str, lambda_=1.0, alpha=0.5, add_intercept=None, with_intercept=None)
ps.lasso_formula(formula: str, lambda_=1.0, add_intercept=None, with_intercept=None)
ps.wls_formula(formula: str, weights, add_intercept=None, with_intercept=None, solve_method=None, alias_tolerance=1e-7)
# Note: wls_formula takes a weights positional arg (column name or expr) after formula
ps.rls_formula(formula: str, forgetting_factor=0.99, add_intercept=None, with_intercept=None, initial_p_diagonal=1e6)
ps.bls_formula(formula: str, lower_bound=None, upper_bound=None, add_intercept=None, with_intercept=None)
ps.nnls_formula(formula: str, add_intercept=None, with_intercept=None)
ps.logistic_formula(formula: str, add_intercept=None, with_intercept=None)
ps.poisson_formula(formula: str, add_intercept=None, with_intercept=None)
ps.negative_binomial_formula(formula: str, theta=None, add_intercept=None, with_intercept=None, estimate_dispersion=False)
ps.tweedie_formula(formula: str, var_power=1.5, add_intercept=None, with_intercept=None)
ps.probit_formula(formula: str, add_intercept=None, with_intercept=None)
ps.cloglog_formula(formula: str, add_intercept=None, with_intercept=None)
ps.alm_formula(formula: str, distribution="normal", add_intercept=None, with_intercept=None)
ps.penalized_glm_formula(formula: str, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, offset=None, add_intercept=True, max_iter=100, tol=1e-8)
# Note: R's formula offset() term is not parsed — pass offset= as a column/expression directly.
ps.aft_formula(formula: str, event, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9)
# Note: formula's left-hand side is the time column; event is passed separately (not formula syntax).
```

**Formula summary variants** (return `List[Struct{term,estimate,std_error,statistic,p_value}]`):

```python
# verify: skip -- formula expression reference (formula: str uses type annotation syntax, not runnable Python)
ps.ols_formula_summary(formula: str, add_intercept=None, with_intercept=None, solve_method=None, hc_type=None, alias_tolerance=1e-7)
ps.ridge_formula_summary(formula: str, lambda_=1.0, add_intercept=None, with_intercept=None, solve_method=None)
ps.elastic_net_formula_summary(formula: str, lambda_=1.0, alpha=0.5, add_intercept=None, with_intercept=None)
ps.lasso_formula_summary(formula: str, lambda_=1.0, add_intercept=None, with_intercept=None)
ps.logistic_formula_summary(formula: str, add_intercept=None, with_intercept=None)
ps.poisson_formula_summary(formula: str, add_intercept=None, with_intercept=None)
ps.alm_formula_summary(formula: str, distribution="normal", add_intercept=None, with_intercept=None)
ps.penalized_glm_formula_summary(formula: str, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, vcov_type="laplace", conf_level=0.95, offset=None, add_intercept=True, max_iter=100, tol=1e-8)
# Note: returns the widened 7-field {term, estimate, std_error, statistic, p_value, ci_lower, ci_upper}
ps.aft_formula_summary(formula: str, event, distribution="weibull", priors=None, vcov_type="laplace", conf_level=0.95, add_intercept=True, max_iter=100, tol=1e-9)
# Note: same widened 7-field schema.
```

**Formula predict variants** (same `interval`/`level`/`null_policy`/`name` kwargs as base predict):

```python
# verify: skip -- formula expression reference (formula: str uses type annotation syntax, not runnable Python)
ps.ols_formula_predict(formula: str, add_intercept=True, solve_method=None, interval=None, level=0.95, null_policy="drop", name=None, alias_tolerance=1e-7)
ps.ridge_formula_predict(formula: str, lambda_=1.0, add_intercept=True, solve_method=None, interval=None, level=0.95, null_policy="drop", name=None)
ps.elastic_net_formula_predict(formula: str, lambda_=1.0, alpha=0.5, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.lasso_formula_predict(formula: str, lambda_=1.0, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.logistic_formula_predict(formula: str, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.poisson_formula_predict(formula: str, add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.alm_formula_predict(formula: str, distribution="normal", add_intercept=True, interval=None, level=0.95, null_policy="drop", name=None)
ps.penalized_glm_formula_predict(formula: str, family="poisson", link=None, theta=None, power=None, threshold=0.5, lambda_=0.0, estimate_dispersion=False, priors=None, offset=None, add_intercept=True, max_iter=100, tol=1e-8, predict_type="response", null_policy="drop", name=None)
ps.aft_formula_predict_quantile(formula: str, event, p=0.5, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_formula_predict_median(formula: str, event, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_formula_predict_survival(formula: str, event, *, t, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
ps.aft_formula_predict_cdf(formula: str, event, *, t, distribution="weibull", priors=None, add_intercept=True, max_iter=100, tol=1e-9, null_policy="drop", name=None)
# Note: formula's left-hand side is the time column; event is passed separately (not formula
# syntax). t= is keyword-only and required for _survival/_cdf (must be finite and > 0).
```

---

### Regression Expressions — Diagnostics

```python
# verify: skip -- diagnostics expression reference (group_sizes: list[int] uses type annotation syntax; ps and x not in scope)
# Per-observation diagnostics (one combined expression, broom::augment-style):
ps.augment(y, *x, model="ols", weights=None, residual_type=None, add_intercept=True,
           theta=None, var_power=1.5, link_power=None, max_iter=100, tol=1e-8)
# model: "ols" | "wls" | "logistic" | "probit" | "cloglog" | "poisson" |
#        "negative_binomial" | "tweedie" | "gamma"
# weights: required (and only valid) with model="wls"
# residual_type: "response" | "pearson" | "deviance" -- defaults to "response" for
#                ols/wls, "deviance" for every GLM (matching R's broom::augment)
# theta: fixed NegBin dispersion (model="negative_binomial" only); None estimates it
# var_power/link_power: Tweedie only; link_power=None uses the canonical link (1-var_power)
# Returns Struct{fitted, residual, std_residual, stud_residual, leverage, cooks_d, dffits,
#   loo_residual, loo_fitted,               # (0.10.0) exact leave-one-out, ols/wls; NaN for GLMs
#   approx_loo_fitted, approx_loo_residual} # (0.10.0) one-step LOO approximation, GLMs; NaN for ols/wls
# one row per input row (returns_scalar=False, like the *_predict expressions)
# LOO values are NaN at rows with leverage 1

# Structural / multicollinearity:
ps.condition_number(*x, add_intercept=None, with_intercept=None)
ps.vif(*x)
ps.generalized_vif(*x, group_sizes: list[int])          # GVIF for grouped predictors
# (0.11.0) trailing fields df (cols per group) and adjusted_gvif = GVIF^(1/(2*df)) (car::vif)
ps.variance_decomposition(*x, add_intercept=None, with_intercept=None)   # (0.11.0) BKW, olsrr::ols_eigen_cindex
# -> Struct{eigenvalue, condition_index: List[f64], proportions: List[List[f64]] (row = component,
#    col = coefficient, intercept first), n_observations}
ps.high_vif_predictors(*x, threshold=10.0)

# Influence:
ps.leverage(*x, add_intercept=None, with_intercept=None)
ps.cooks_distance(y, *x, add_intercept=None, with_intercept=None)
ps.dffits(y, *x, add_intercept=None, with_intercept=None)
ps.influential_cooks(y, *x, threshold=None, add_intercept=None, with_intercept=None)
ps.influential_dffits(y, *x, threshold=None, add_intercept=None, with_intercept=None)
ps.high_leverage_points(*x, threshold=None, add_intercept=True)   # no y arg

# Residuals:
ps.standardized_residuals(y, *x, add_intercept=None, with_intercept=None)
ps.studentized_residuals(y, *x, add_intercept=None, with_intercept=None)
ps.externally_studentized_residuals(y, *x, add_intercept=None, with_intercept=None)
ps.residual_outliers(y, *x, threshold=2.0, add_intercept=None, with_intercept=None)

# GLM model checks:
ps.check_binary_separation(y, *x)   # per-predictor check; ps.detect_separation (above) is the exact LP check
ps.check_count_sparsity(y, *x)

# GLM residual diagnostics — Logistic:
ps.logistic_pearson_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.logistic_deviance_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.logistic_working_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.pearson_chi_squared_logistic(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)

# GLM residual diagnostics — Poisson:
ps.poisson_pearson_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.poisson_deviance_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.poisson_working_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.pearson_chi_squared_poisson(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)

# GLM residual diagnostics — Gamma:
ps.gamma_dispersion_deviance(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.gamma_dispersion_pearson(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.gamma_pearson_chi_squared(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.gamma_standardized_pearson_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
ps.gamma_standardized_deviance_residuals(y, *x, lambda_=0.0, add_intercept=None, with_intercept=None)
```

---

### Regression Expressions — Empirical-Bayes Shrinkage

```python
# verify: skip -- shrinkage expression reference (ps and columns not in scope)
ps.eb_shrink(estimate, std_error, method="dl", tau_squared=None) -> pl.Expr
# estimate/std_error: per-row point estimate and its SE (e.g. one per store/study), or column names
# method: "dl" (DerSimonian-Laird, matching metafor::rma(method="DL")) | "none" (tau_squared=0, complete pooling)
# tau_squared: overrides the estimator with a fixed value when given; must be finite and >= 0
```

**Returns:** `Struct{shrunken, shrunken_se, weight, mu, mu_se, tau_squared, i_squared, q, n_groups}`
— one row per input row (`returns_scalar=False`), unlike the one-row `List[Struct]` shape used
by the post-hoc pairwise tests (`polars-statistics-anova`). `mu`/`mu_se`/`tau_squared`/
`i_squared`/`q`/`n_groups` are whole-sample scalars, repeated identically on every row.

**R equivalent:** `rma(yi = estimate, sei = std_error, method = "DL")` for
`mu`/`tau_squared`/`q`/`i_squared`, then `blup(fit)$pred`/`blup(fit)$se` for
`shrunken`/`shrunken_se`. Use `.over(family)` (or `group_by(family).agg(...)`) to shrink
several independent families of estimates within one DataFrame.

---

### R-style Formula Parser

End users typically call `ps.ols_formula(...)` — use the parser directly only for advanced expansion.

```python
from polars_statistics.formula.parser import FormulaParser
from polars_statistics.formula.expander import expand_terms_to_expressions

parser = FormulaParser()
parsed = parser.parse("y ~ x1 + x2 + x1:x2")
# parsed.response -> "y"
# parsed.terms -> list of Term objects

x_exprs, term_names = expand_terms_to_expressions(parsed.terms)
# x_exprs: list of pl.Expr ready to pass to ps.ols(response, *x_exprs)
# term_names: list of str (e.g. ["x1", "x2", "x1:x2"])
```

**Formula syntax reference:**

| Syntax | Meaning |
|--------|---------|
| `"y ~ x1 + x2"` | Main effects only |
| `"y ~ x1 * x2"` | Full crossing: expands to `x1 + x2 + x1:x2` |
| `"y ~ x1:x2"` | Interaction term only (no main effects) |
| `"y ~ poly(x, 2)"` | Orthogonal polynomial (Legendre, degree 2, centered within group) |
| `"y ~ poly(x, 2, raw=True)"` | Raw (non-centered) polynomial powers |
| `"y ~ I(x^2)"` | Explicit power transform |

## Worked Examples

### Example 1: OLS via Expression API (group_by)

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
n = 200
df = pl.DataFrame({
    "group": ["A"] * 100 + ["B"] * 100,
    "y": rng.normal(0, 1, n).tolist(),
    "x1": rng.normal(0, 1, n).tolist(),
    "x2": rng.normal(0, 1, n).tolist(),
})

# Per-group OLS — returns struct per group
result = df.group_by("group").agg(
    ps.ols("y", "x1", "x2").alias("model")
)
# Extract R²:
result.with_columns(
    pl.col("model").struct.field("r_squared").alias("r2")
)

# Tidy coefficient table per group
coef_df = (
    df.group_by("group")
    .agg(ps.ols_summary("y", "x1", "x2").alias("coef"))
    .explode("coef")
    .unnest("coef")
)
```

### Example 2: OLS PyModel — sklearn-style

```python
import numpy as np
from polars_statistics import OLS

rng = np.random.default_rng(42)
X = rng.normal(0, 1, (100, 2))
y = X[:, 0] * 2.0 + X[:, 1] * -1.5 + rng.normal(0, 0.5, 100)

m = OLS(add_intercept=True).fit(X, y)
assert m.is_fitted()
print(m.r_squared)          # float
print(m.summary())          # human-readable table
y_hat = m.predict(X)        # numpy array

# HC-robust inference:
hc = m.hc_inference(X, hc_type="hc3")
print(hc["std_errors"])

# Convert to dict:
d = m.to_dict()             # {"coefficients": [...], "r_squared": ..., ...}
```

### Example 3: Ridge regression

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({"y": [1., 2., 3., 4., 5.], "x1": [1., 2., 3., 4., 5.], "x2": [5., 4., 3., 2., 1.]})

# Expression API
result = df.select(ps.ridge("y", "x1", "x2", lambda_=0.1).alias("m"))

# PyModel API
import numpy as np
from polars_statistics import Ridge
X = df.select("x1", "x2").to_numpy()
y = df["y"].to_numpy()
m = Ridge(lambda_=0.1, add_intercept=True).fit(X, y)
print(m.coefficients, m.lambda_value)
```

### Example 4: Logistic regression with predictions

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "y":  [0., 0., 1., 1., 0., 1., 1., 0.],
    "x1": [1., 2., 3., 4., 1., 3., 5., 2.],
    "x2": [2., 1., 4., 3., 1., 5., 4., 2.],
})

# Per-row predicted probabilities using .over()
result = df.with_columns(
    ps.logistic_predict("y", "x1", "x2", interval="confidence", level=0.95)
    .alias("pred")
).unnest("pred")
# Columns: y, x1, x2, logistic_prediction, logistic_lower, logistic_upper
```

### Example 5: R-style formula with interactions

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "group": ["A"] * 60 + ["B"] * 60,
    "y":     [float(i) + (i % 3) for i in range(120)],
    "x1":    [float(i % 10) for i in range(120)],
    "x2":    [float((i + 5) % 8) for i in range(120)],
})

# Full crossing with formula — expands to x1 + x2 + x1:x2
result = df.group_by("group").agg(
    ps.ols_formula("y ~ x1 * x2").alias("model")
)

# Formula predict with prediction intervals
result = df.with_columns(
    ps.ols_formula_predict(
        "y ~ x1 * x2",
        interval="prediction",
        level=0.95,
        name="ols"
    ).over("group").alias("pred")
).unnest("pred")
```

### Example 6: Diagnostics — VIF and Cook's distance

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "y":  [1., 2., 3., 4., 5., 10.],   # last row is influential
    "x1": [1., 2., 3., 4., 5., 6.],
    "x2": [2., 4., 6., 8., 10., 12.],  # x2 = 2*x1 → high VIF
})

# Variance inflation factors
vif = df.select(ps.vif("x1", "x2"))

# Cook's distance to detect influential observations
cooks = df.select(ps.cooks_distance("y", "x1", "x2").alias("cooks_d"))

# Find influential points using default 4/n threshold
influential = df.select(ps.influential_cooks("y", "x1", "x2").alias("influential"))
```

### Example 7: WLS with weights

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "y":  [1., 2., 3., 4., 5.],
    "w":  [1., 2., 1., 2., 1.],   # observation weights
    "x":  [1., 2., 3., 4., 5.],
})

# Expression API: weights BEFORE *x
result = df.select(ps.wls("y", "w", "x").alias("m"))

# PyModel API: 3-arg fit(x, y, weights)
import numpy as np
from polars_statistics import WLS
X = df.select("x").to_numpy()
y = df["y"].to_numpy()
w = df["w"].to_numpy()
m = WLS(add_intercept=True).fit(X, y, w)
print(m.coefficients)
```

### Example 8: ALM with non-Gaussian distribution

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "y":  [0.1, 0.4, 0.6, 0.8, 0.9, 0.2, 0.7, 0.5],
    "x1": [1., 2., 3., 4., 5., 1., 3., 2.],
})

# Beta-distributed outcome (y in (0,1))
result = df.select(ps.alm("y", "x1", distribution="beta").alias("m"))

# Per-row predictions
result_pred = df.with_columns(
    ps.alm_predict("y", "x1", distribution="beta").alias("pred")
).unnest("pred")
```

### Example 9: Robust-regression inference and RANSAC's inlier fit

```python
import numpy as np
from polars_statistics import Huber, RANSAC, OLS

rng = np.random.default_rng(0)
n = 60
x = rng.normal(0, 1, n)
y = 2.0 * x + 1.0 + rng.normal(0, 0.3, n)
y[:5] += 20.0   # plant outliers in the first 5 rows
X = x.reshape(-1, 1)

# Huber: opt into Wald inference with compute_inference=True
h = Huber(compute_inference=True).fit(X, y)
print(h.std_errors)   # array of per-coefficient SEs (None when compute_inference=False)
print(h.p_values)

# RANSAC: same opt-in inference, plus the inlier-only fit statistics
r = RANSAC(compute_inference=True, random_state=0).fit(X, y)
print(r.n_inliers, r.std_errors, r.p_values)

# RANSAC.inlier_fit() returns a real fitted OLS instance on the inlier rows only
inlier_model = r.inlier_fit()
print(inlier_model.summary())
assert np.allclose(inlier_model.coefficients, r.coefficients)

# OLS.leverage_new() scores leverage for new observations against the fitted design
ols = OLS(add_intercept=True).fit(X, y)
print(ols.leverage_new(X[:3]))   # one leverage value per new row
```

### Example 10: Penalized Poisson with an exposure offset and priors; AFT with censoring

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import AFT

rng = np.random.default_rng(3)
n = 100
group = ["A"] * 50 + ["B"] * 50
x1 = rng.normal(0, 1, n)
log_exposure = rng.normal(0, 0.3, n)
mu = np.exp(0.2 + 0.5 * x1 + log_exposure)
y = rng.poisson(mu).astype(float)

df = pl.DataFrame({"group": group, "y": y, "x1": x1, "log_exposure": log_exposure})

# Penalized Poisson with an exposure offset and a Gaussian prior on x1, per group
glm_result = df.group_by("group").agg(
    ps.penalized_glm(
        "y", "x1",
        family="poisson",
        offset="log_exposure",
        priors=[None, ("normal", 0.0, 1.0)],   # flat on the intercept, N(0, 1) on x1
    ).alias("model")
)
print(glm_result.unnest("model").select("group", "coefficients", "dispersion"))

# Tidy summary with confidence intervals (7-field widened schema)
glm_summary = (
    df.select(
        ps.penalized_glm_summary(
            "y", "x1", family="poisson", offset="log_exposure",
            priors=[None, ("normal", 0.0, 1.0)],
        ).alias("s")
    )
    .explode("s")
    .unnest("s")
)
print(glm_summary)
assert "ci_lower" in glm_summary.columns

# AFT: Weibull survival model with right censoring
time_scale = 0.7
eta = 1.0 + 0.5 * x1
log_t = eta + time_scale * rng.gumbel(size=n)   # extreme-value errors -> Weibull AFT
time = np.exp(log_t)
censor_time = rng.exponential(scale=np.median(time) * 1.5, size=n)
observed_time = np.minimum(time, censor_time)
event = (time <= censor_time).astype(float)

aft_df = pl.DataFrame({"time": observed_time.tolist(), "event": event.tolist(), "x1": x1.tolist()})

X = aft_df.select("x1").to_numpy()
m = AFT(distribution="weibull").fit(X, aft_df["time"].to_numpy(), aft_df["event"].to_numpy())
print(m.predict_median(X[:5]))   # predicted median survival time per row
assert m.coefficients.shape[0] == 1

# Expression form: predicted survival probability S(t=5.0 | x)
survival_df = aft_df.select(
    ps.aft_predict_survival("time", "event", "x1", t=5.0).alias("pred")
).unnest("pred")
assert "aft_predict_survival_prediction" in survival_df.columns
```

### Example 11: ps.augment per-observation diagnostics for a Poisson GLM, per group

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import Poisson

rng = np.random.default_rng(5)
n = 60
group = ["A"] * 30 + ["B"] * 30
x1 = rng.normal(0, 1, n)
mu = np.exp(0.3 + 0.6 * x1)
y = rng.poisson(mu).astype(float)

df = pl.DataFrame({"group": group, "y": y, "x1": x1})

# Expression form: residuals/leverage/Cook's distance/DFFITS, analysed independently per group
aug = df.with_columns(
    ps.augment("y", "x1", model="poisson").over("group").alias("aug")
).unnest("aug")
print(aug.select("group", "y", "x1", "fitted", "cooks_d").head())

# PyModel equivalent — same model, always describes exactly what the instance was fit with
X = df.select("x1").to_numpy()
m = Poisson().fit(X, y)
aug_dict = m.augment(X, y)
assert set(aug_dict.keys()) == {
    "fitted", "residual", "std_residual", "stud_residual", "leverage", "cooks_d",
    "dffits", "loo_residual", "loo_fitted", "approx_loo_fitted", "approx_loo_residual",
    "resid_type",
}
print(aug_dict["resid_type"])   # "deviance" -- the GLM default
```

### Example 12: GLMM Negative Binomial with an exposure offset and per-factor random slopes

```python
import numpy as np
from polars_statistics import GLMM

rng = np.random.default_rng(7)
n = 200
X = rng.normal(0, 1, (n, 1))
factor_a = np.repeat(np.arange(10), 20)
factor_b = np.tile(np.arange(4), 50)
offset = rng.uniform(0.5, 2.0, n)
mu = offset * np.exp(0.3 + 0.5 * X[:, 0])
y = rng.negative_binomial(5, 5 / (5 + mu)).astype(float)

# factor_a gets a random slope on feature 0; factor_b keeps only a random intercept
model = GLMM.negative_binomial(random_slopes_per_factor=[[0], []])
model.fit_crossed(X, y, [factor_a, factor_b], offset=np.log(offset))

print(model.nb_theta, model.n_factors)          # estimated NB dispersion; 2 crossed factors
print(model.factor_random_sd(0))                # factor_a's random-slope SD vector
print(model.factor_random_sd(1))                # factor_b's random-intercept-only SD vector
assert model.n_factors == 2
assert model.model_info["model_type"] == "glmm"
```

### Example 13: Empirical-Bayes shrinkage of noisy per-group estimates

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "store": ["s1", "s2", "s3", "s4", "s5"],
    "estimate": [0.12, 0.35, -0.05, 0.40, 0.08],
    "std_error": [0.10, 0.30, 0.05, 0.35, 0.09],
})

result = df.with_columns(
    ps.eb_shrink("estimate", "std_error").alias("eb")
).unnest("eb")
print(result.select("store", "estimate", "shrunken", "shrunken_se", "mu", "tau_squared"))

# Several independent families in one frame, shrunk independently with .over():
df_families = pl.DataFrame({
    "family": ["a", "a", "a", "b", "b", "b"],
    "estimate": [0.12, 0.35, -0.05, 1.2, 0.9, 1.5],
    "std_error": [0.10, 0.30, 0.05, 0.40, 0.25, 0.50],
})
shrunk = df_families.with_columns(
    ps.eb_shrink("estimate", "std_error").over("family").alias("eb")
).unnest("eb")
print(shrunk.select("family", "estimate", "shrunken", "mu"))
```

### Example 14: Prediction standard errors and intervals (PyModel and expression)

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import OLS, Logistic

rng = np.random.default_rng(0)
n = 40
X = rng.normal(size=(n, 2))
y = 1 + X @ [2.0, -1.0] + rng.normal(scale=0.5, size=n)
yb = (X[:, 0] + rng.normal(size=n) > 0).astype(float)

ols = OLS().fit(X, y)
conf = ols.predict_se(X[:3])                          # mean response, 95% t interval
pred = ols.predict_se(X[:3], level=0.9, interval="prediction")
print(conf["fit"], conf["se_fit"], conf["df"], conf["residual_scale"])
print(pred["lower"], pred["upper"])                   # wider: fit +- t * sqrt(se_fit^2 + sigma^2)

logit = Logistic().fit(X, yb)
link = logit.predict_se(X[:3], scale="link")          # log-odds and their SE
resp = logit.predict_se(X[:3])                        # probabilities; interval stays inside [0, 1]
assert resp["df"] == float("inf") and resp["residual_scale"] is None

# Expression form: se=True appends a trailing <prefix>_se field
df = pl.DataFrame({"y": y, "yb": yb, "x1": X[:, 0], "x2": X[:, 1]})
out = df.select(
    ps.ols_predict("y", "x1", "x2", interval="confidence", se=True).alias("p"),
    ps.logistic_predict("yb", "x1", "x2", se=True).alias("q"),
)
p = out["p"].struct.unnest()
q = out["q"].struct.unnest()
assert p.columns == ["ols_prediction", "ols_lower", "ols_upper", "ols_se"]
assert q.columns[-1] == "logistic_se"
assert np.allclose(p["ols_se"].to_numpy(), ols.predict_se(X)["se_fit"])
assert np.allclose(q["logistic_se"].to_numpy(), logit.predict_se(X)["se_fit"], rtol=1e-5)
```

### Example 15: Robust and clustered covariance for OLS / WLS

```python
import numpy as np
from polars_statistics import OLS

rng = np.random.default_rng(1)
n = 60
firm = np.repeat(np.arange(12), 5)                    # 12 clusters of 5
year = np.tile(np.arange(5), 12)
X = rng.normal(size=(n, 2))
y = 0.5 + X @ [1.0, -0.5] + rng.normal(size=12)[firm] + rng.normal(size=n)

m = OLS().fit(X, y)
v = m.vcov()                                          # (3, 3), intercept first
assert np.allclose(np.sqrt(np.diag(v))[1:], m.std_errors)

v_hc3 = m.hc_vcov(X, "hc3")                           # sandwich::vcovHC(type = "HC3")
v_cl = m.cluster_vcov(X, firm)                        # sandwich::vcovCL(cluster = ~firm), HC1
v_2way = m.cluster_vcov(X, np.c_[firm, year])         # two-way clustering (firm and year)
v_robcov = m.cluster_vcov(X, firm, "hc0", cadjust=False)   # rms::robcov
print("cluster SEs:", np.sqrt(np.diag(v_cl)))
```

### Example 16: Nested F test, ANOVA table, heteroskedasticity and separation tests

```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(2)
n = 80
df = pl.DataFrame({
    "g": ["a"] * 40 + ["b"] * 40,
    "x1": rng.normal(size=n),
    "x2": rng.normal(size=n),
    "x3": rng.normal(size=n),
}).with_columns(
    y=1 + 2 * pl.col("x1") - pl.col("x2") + pl.Series(rng.normal(size=n)),
)

# Does adding x2 and x3 to y ~ x1 improve the fit? R anova(lm(y ~ x1), lm(y ~ x1 + x2 + x3))
f = df.select(ps.nested_f_test("y", reduced=["x1"], full=["x1", "x2", "x3"]).alias("f"))["f"][0]
print(f["f_statistic"], f["df1"], f["df2"], f["p_value"])
assert (f["df1"], f["df2"]) == (2, 76)

# Sequential (type I) and partial (type II) ANOVA tables, one row per term
tab = df.select(ps.anova_table("y", "x1", "x2", "x3", anova_type="II").alias("a"))
print(tab.select(pl.col("a").struct.field("term", "df", "f_statistic", "p_value")).explode(pl.all()))

# Heteroskedasticity tests, per group
het = df.group_by("g", maintain_order=True).agg(
    ps.breusch_pagan("y", "x1", "x2").alias("bp"),
    ps.white_test("y", "x1", "x2").alias("white"),
)
print(het.with_columns(pl.col("bp").struct.field("p_value").alias("bp_p")).select("g", "bp_p"))

# Exact separation check before fitting a logistic model: x1 + x2 > 0 separates the classes,
# which the per-predictor check cannot see
sep = pl.DataFrame({"x1": [-2.0, 1.0, -1.0, 2.0, 0.5, -0.5], "x2": [1.0, -2.0, 2.0, -1.0, 0.5, -0.5]})
sep = sep.with_columns(yb=((pl.col("x1") + pl.col("x2")) > 0).cast(pl.Float64))
r = sep.select(
    ps.detect_separation("yb", "x1", "x2").alias("exact"),
    ps.check_binary_separation("yb", "x1", "x2").alias("per_predictor"),
)
print(r["exact"][0])                                  # separated, infinite, direction
assert r["exact"][0]["separated"] is True
```

### Example 17: Leave-one-out, PRESS and regression-diagnostic plots

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import OLS, Ridge, Poisson

rng = np.random.default_rng(3)
n = 30
X = rng.normal(size=(n, 2))
y = 1 + X @ [1.5, -0.7] + rng.normal(scale=0.4, size=n)

m = OLS().fit(X, y)
press = m.press(X, y)                                 # exact LOO, no refits
print(press)                                          # press, press_rmse, loo_r_squared, n
aug = m.augment(X, y)
assert np.isclose(np.sum(aug["loo_residual"] ** 2), press["press"])

ridge_loo = Ridge(lambda_=0.5).fit(X, y).loo(X, y)    # exact ridge LOO
print(ridge_loo["press"], ridge_loo["loo_r_squared"])

pr = m.partial_residuals(X, y)                        # component + residual plot data, (n, p)
av = m.added_variable(X, y)                           # added-variable plot data, (n, p)
assert np.allclose(av["slope"], m.coefficients)       # each AV slope equals the coefficient

# GLMs: one-step approximate LOO in the augment output (exact loo_* fields are NaN)
counts = rng.poisson(np.exp(0.3 + 0.4 * X[:, 0])).astype(float)
a = Poisson().fit(X, counts).augment(X, counts)
assert np.isnan(a["loo_fitted"]).all() and np.isfinite(a["approx_loo_fitted"]).all()

df = pl.DataFrame({"y": y, "x1": X[:, 0], "x2": X[:, 1]})
loo = df.select(ps.augment("y", "x1", "x2").alias("a")).unnest("a")
print(loo.select("fitted", "loo_fitted", "loo_residual").head(3))
```

### Example 18: v0.10.0 model options

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import ARD, GLMM, BayesianRidge, Huber, Poisson, PSpline, Quantile, Ridge, TheilSen

rng = np.random.default_rng(4)
n = 60
X = rng.normal(size=(n, 2))
y = 1 + X @ [2.0, -1.0] + rng.normal(scale=0.5, size=n)
w = rng.uniform(0.5, 2.0, n)
counts = rng.poisson(np.exp(0.2 + 0.3 * X[:, 0])).astype(float)

# Prior weights (R glm(weights=)) and quasi-Poisson SEs
qp = Poisson(estimate_dispersion=True).fit(X, counts, weights=w)
print("dispersion:", qp.dispersion)                   # Pearson estimate; 1.0 without the option
assert Poisson().fit(X, counts).dispersion == 1.0

# L1-penalised quantile regression (sklearn QuantileRegressor), PyModel and expression
q = Quantile(tau=0.5, alpha=0.05).fit(X, y, weights=w)
df = pl.DataFrame({"y": y, "x1": X[:, 0], "x2": X[:, 1]})
print(df.select(ps.quantile("y", "x1", "x2", alpha=0.05).alias("q"))["q"][0]["coefficients"])

# Quantile inference (quantreg summary.rq / predict.rq) and the quantile process (0.11.0)
qm = Quantile(tau=0.5).fit(X, y)
inf = qm.inference(X, y, se="nid")
print(inf["std_error"], inf["p_value"])
print(qm.predict_interval(X[:3], level=0.9)["lower"])
print(df.select(ps.quantile_summary("y", "x1", "x2", se="iid").alias("s"))["s"][0])
print(df.select(ps.quantile_process("y", "x1", "x2", taus=[0.25, 0.5, 0.75]).alias("p"))["p"][0])

# na_action="exclude" (R na.exclude): residuals padded with NaN at the dropped rows (0.11.0)
Xn = X.copy()
Xn[0, 0] = np.nan
r_ex = Ridge(lambda_=1.0, na_action="exclude").fit(Xn, y)
assert len(r_ex.residuals) == len(y) and np.isnan(r_ex.residuals[0])
assert r_ex.n_na_removed == 1

# Huber with the scale estimated jointly (sklearn HuberRegressor)
hj = Huber(scale="joint").fit(X, y)
print(df.select(ps.huber("y", "x1", "x2", scale="joint").alias("h"))["h"][0]["coefficients"])

# Ridge that only shrinks when the design is ill-conditioned
r = Ridge(lambda_=5.0, conditioning_aware=(1e-6, 1e6)).fit(X, y)
print("effective lambda:", r.effective_lambda)        # 1e-6 here: X is well conditioned

# Theil-Sen confidence intervals: exact (Sen 1968) for one predictor, bootstrap otherwise
ts = TheilSen(compute_inference=True).fit(X[:, :1], y)
print(ts.ci_method, ts.conf_interval_lower, ts.conf_interval_upper, ts.p_values)

# Bayesian credible intervals and predictive SDs (scikit-learn)
br = BayesianRidge().fit(X, y)
ci = br.credible_intervals(0.9)                       # level, sd, lower, upper, intercept_sd, intercept_interval
print(ci["lower"], ci["upper"], br.predict_std(X[:2]))
ARD().fit(X, y).credible_intervals()

# GLMM with lmerTest Satterthwaite degrees of freedom
group = np.repeat(np.arange(10), 6)
yg = y + rng.normal(size=10)[group]
gm = GLMM.gaussian(satterthwaite=True).fit(X, yg, group)
inf = gm.inference(ddf="satterthwaite")               # std_errors, statistics, df, p_values, conf_low, conf_high
print(gm.satterthwaite_df, inf["p_values"])
print(gm.vcov.shape, gm.random_effects_se.shape)      # (3, 3), one SE per group

# P-spline: the GCV-selected smoothing parameter (mgcv sp)
xs = np.sort(rng.uniform(0, 10, 80))
sp = PSpline(n_basis=12).fit(xs[:, None], np.sin(xs) + rng.normal(scale=0.2, size=80))
print("lambda:", sp.lambda_)
```

### Example 19: Cox proportional hazards — fit, PH test, survival curves; AFT curves

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import AFT, CoxPH

rng = np.random.default_rng(28)
n = 200
age = rng.normal(60, 8, n)
sex = rng.integers(0, 2, n).astype(float)
hazard = 0.01 * np.exp(0.03 * (age - 60) - 0.5 * sex)
t_event = rng.exponential(1 / hazard)
t_cens = rng.uniform(20, 200, n)
time = np.minimum(t_event, t_cens)
event = (t_event <= t_cens).astype(float)
X = np.column_stack([age, sex])

cox = CoxPH(ties="efron").fit(X, time, event)
print(cox.hazard_ratios, cox.p_values, cox.concordance)
zph = cox.cox_zph()                                   # cox.zph: per-term and global PH tests
print(zph["chisq"], zph["global_p_value"])
curve = cox.predict_survival([60.0, 1.0])             # survfit(fit, newdata): dict of arrays
assert np.all(np.diff(curve["surv"]) <= 0)
mart = cox.residuals("martingale")                    # also deviance, score, schoenfeld, dfbeta(s)
assert mart.shape == (n,)

df = pl.DataFrame({"time": time, "event": event, "age": age, "sex": sex,
                   "clinic": rng.integers(0, 4, n)})
fit = df.select(ps.coxph("time", "event", "age", "sex", strata="clinic").alias("cox"))
print(fit["cox"][0]["coefficients"], fit["cox"][0]["concordance"])
summ = df.select(ps.coxph_summary("time", "event", "age", "sex", cluster="clinic").alias("s"))
print(summ.explode("s").unnest("s"))                  # cluster-robust std_error
print(df.select(ps.cox_zph("time", "event", "age", "sex").alias("z"))["z"][0]["global_p_value"])
surv100 = df.with_columns(
    ps.coxph_predict("time", "event", "age", "sex", type="survival", t=100.0).alias("p")
).unnest("p")
print(surv100.select("coxph_predict_prediction", "coxph_predict_lower", "coxph_predict_upper").head(3))

# AFT: whole survival curves / several quantiles per row, and survreg(cluster=) SEs
aft = AFT(distribution="weibull").fit(X, time, event)
print(aft.survival_curve(X[:2], [50.0, 100.0]))       # (2, 2)
print(aft.quantiles(X[:2], [0.25, 0.5]))
print(aft.cluster_vcov(X, time, event, df["clinic"].to_numpy()).shape)
print(df.select(ps.aft_predict_quantiles("time", "event", "age", "sex", probs=[0.25, 0.5]).alias("q"))["q"][0])
```

### Example 20: v0.11.0 GLM, mixed-model, linear and diagnostic options

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import GLMM, WLS, Gamma, LmDynamic, Logistic, PenalizedGLM, Ridge, RLS

rng = np.random.default_rng(11)
n = 240
X = rng.normal(size=(n, 2))
eta = -0.2 + 0.8 * X[:, 0] - 0.4 * X[:, 1]

# Binomial GLM on proportions with trial weights (R glm(cbind(s, f) ~ x))
trials = rng.integers(5, 20, n).astype(float)
succ = rng.binomial(trials.astype(int), 1 / (1 + np.exp(-eta)))
lg = Logistic().fit(X, succ / trials, weights=trials)
print(lg.family, lg.converged, lg.vcov().shape)        # {'name': 'binomial', 'link': 'logit'} True (3, 3)
assert lg.prior_weights.shape == (n,)
gm = Gamma(link_power=-1.0).fit(X, np.exp(1 + 0.1 * X[:, 0]) * rng.gamma(5, 0.2, n))
print(gm.family)                                        # inverse link: link_power -1

# Logistic expression with Wald inference; penalized GLM predict with a confidence interval
df = pl.DataFrame({"y": (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float),
                   "x1": X[:, 0], "x2": X[:, 1], "cnt": rng.poisson(np.exp(0.3 + 0.5 * X[:, 0]))})
lr = df.select(ps.logistic_regression("y", "x1", "x2", compute_inference=True).alias("m"))["m"][0]
print(lr["p_values"], lr["intercept_std_error"])
print(Logistic().fit(X, df["y"].to_numpy()).working_residuals[:3])
pi = df.with_columns(ps.penalized_glm_predict("cnt", "x1", "x2", family="poisson",
                                              interval="confidence").alias("p")).unnest("p")
print(pi.select("penalized_glm_prediction", "penalized_glm_lower", "penalized_glm_upper").head(2))

# PenalizedGLM: SE of predictions and partial residuals (R residuals(glm, type = "partial"))
pg = PenalizedGLM(family="poisson").fit(X, df["cnt"].to_numpy().astype(float))
print(pg.predict_se(X[:3])["se_fit"], pg.partial_residuals(X, df["cnt"].to_numpy().astype(float))["terms"])

# GLMM: glmer()'s default joint Laplace (n_agq=1) plus lme4-style getters
grp = np.repeat(np.arange(24), 10)
yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(eta + rng.normal(size=24)[grp])))).astype(float)
gl = GLMM.binomial(n_agq=1).fit(X, yb, grp)
print(gl.aic, gl.bic, gl.sd_random, gl.df_residual)
lo, hi = gl.random_effects_conf_int(0.9)
assert lo.shape == (24, 1)

# WLS fit statistics, Ridge lambda selection on glmnet's scale, RLS online updates
y = 1 + X @ [2.0, -1.0] + rng.normal(size=n)
w = rng.uniform(0.5, 2, n)
wl = WLS().fit(X, y, w)
print(wl.adj_r_squared, wl.f_statistic, wl.aic, wl.residuals.shape)
rg = Ridge(lambda_=0.1, lambda_scaling="glmnet").fit(X, y)
print(rg.vcov().shape, rg.gram_condition_number(X))
rls = RLS(forgetting_factor=0.99).fit(X[:200], y[:200])
pre = rls.update(X[200], y[200])                        # returns the PRE-update prediction
print(pre, rls.p_matrix.shape)                          # (3, 3)

# LmDynamic with the span chosen from the data (greybox lmDynamic(f = NULL))
ld = LmDynamic(auto_span=True).fit(X, y)
print(ld.span, ld.predict_interval(X[:2], level=0.9)["lower"])

# Diagnostics: BKW variance decomposition, GVIF df, nested F by column position, BP with z
dl = pl.DataFrame({"y": y, "x1": X[:, 0], "x2": X[:, 1], "z": X[:, 0] ** 2})
print(dl.select(ps.variance_decomposition("x1", "x2").alias("v"))["v"][0]["condition_index"])
print(dl.select(ps.generalized_vif("x1", "x2", "z", group_sizes=[1, 2]).alias("g"))["g"][0])
print(dl.select(ps.nested_f_test("y", reduced=[0], full=["x1", "x2"]).alias("f"))["f"][0]["p_value"])
print(dl.select(ps.breusch_pagan("y", "x1", "x2", z=["z"]).alias("bp"))["bp"][0])
```

### Example 21: Kaplan-Meier, log-rank, then a stratified Cox model with robust SEs

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import AFT, CoxPH

rng = np.random.default_rng(7)
n = 300
arm = rng.integers(0, 2, n)
age = rng.normal(60, 8, n)
t_event = rng.exponential(1 / (0.02 * np.exp(-0.6 * arm + 0.02 * (age - 60))))
t_cens = rng.uniform(10, 150, n)
df = pl.DataFrame({"time": np.minimum(t_event, t_cens), "event": t_event <= t_cens,
                   "arm": arm, "age": age, "site": rng.integers(0, 6, n)})

# Kaplan-Meier per arm (survfit) and the log-rank test (survdiff)
km = df.group_by("arm").agg(ps.kaplan_meier("time", "event").alias("km")).sort("arm")
curve = km.filter(pl.col("arm") == 0).select(pl.col("km").struct.unnest()).explode(
    "time", "n_risk", "n_event", "n_censor", "survival", "std_err", "ci_lower", "ci_upper",
    "std_err_log")
print(curve.head(3))
lr = df.select(ps.log_rank("time", "event", "arm").alias("lr"))["lr"][0]
print(lr["statistic"], lr["df"], lr["p_value"], lr["observed"], lr["expected"])

# Cox model: robust (sandwich) SEs by site, residual types, stratified survival curve
X = df.select("arm", "age").to_numpy().astype(float)
time, event = df["time"].to_numpy(), df["event"].to_numpy()
cox = CoxPH(ties="efron").fit(X, time, event, strata=df["site"].to_numpy())
print(cox.hazard_ratios, cox.lr_test, cox.lr_p_value, cox.dxy, cox.r_squared)
V = cox.robust_vcov(df["site"].to_numpy())             # coxph(..., cluster = site)
print(np.sqrt(np.diag(V)))
sch = cox.residuals("schoenfeld")                       # (n_events, p)
assert sch.shape[1] == 2
sc = cox.predict_survival([1.0, 60.0], stratum=0)
print(sc["time"][:3], sc["surv"][:3], sc["lower"][:3])

# The same model as an expression: per-row relative risk exp(x'b)
lp = df.with_columns(ps.coxph_predict("time", "event", "arm", "age", strata="site",
                                      type="risk").alias("p")).unnest("p")
print(lp["coxph_predict_prediction"].head(3))

# AFT with survreg(cluster =) SEs in the summary, and a likelihood-ratio test of age
s = df.select(ps.aft_summary("time", "event", "arm", "age", cluster="site").alias("s"))
print(s.explode("s").unnest("s"))
full = AFT().fit(X, time, event)
red = AFT().fit(X[:, :1], time, event)
print(full.lr_test(red), full.model_lr_test())
print(full.score_contributions(X, time, event).shape)
```

### Example 22: Ordinal (proportional odds), multinomial, GLS and mediation (0.14.0)

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import GLS, Mediation, MultinomialLogistic, Ordinal

rng = np.random.default_rng(12)
n = 300
age = rng.normal(50, 10, n)
dose = rng.integers(0, 3, n).astype(float)
latent = 0.05 * (age - 50) + 0.8 * dose + rng.logistic(size=n)
grade = np.array(["low", "medium", "high"])[np.digitize(latent, [0.5, 2.0])]
df = pl.DataFrame({"grade": grade, "age": age, "dose": dose, "site": rng.integers(0, 5, n)})

# Proportional odds (rms::orm / MASS::polr) with an ordered Enum outcome
df = df.with_columns(pl.col("grade").cast(pl.Enum(["low", "medium", "high"])))
fit = df.select(ps.ordinal("grade", "age", "dose").alias("f"))["f"][0]
print(fit["labels"], fit["coefficients"], fit["thresholds"])   # + coef = higher grade
tidy = df.select(ps.ordinal_summary("grade", "age", "dose", cluster="site").alias("s"))
print(tidy.explode("s").unnest("s"))                  # terms y>=medium, y>=high, x1, x2
po = df.select(ps.ordinal_po_test("grade", "age", "dose").alias("po"))["po"][0]
print(po["statistic"], po["df"], po["p_value"])       # small p: parallel slopes doubtful
probs = df.with_columns(ps.ordinal_predict_proba("grade", "age", "dose").alias("p")).unnest("p")
print(probs.select("ordinal_proba_class", "ordinal_proba_probabilities").head(3))

# The class: string labels in an explicit order, polr thresholds, predicted probabilities
X = df.select("age", "dose").to_numpy()
m = Ordinal(link="logistic").fit(X, list(grade), levels=["low", "medium", "high"])
print(m.labels, m.coefficients, m.thresholds, m.lr_p_value)
print(m.predict_proba(X[:2]), m.proportional_odds_test([1]))

# Unordered classes: multinomial logistic (C=inf = unpenalized, as nnet::multinom)
mn = MultinomialLogistic(C=float("inf")).fit(X, list(grade))
print(mn.labels, mn.coefficients.shape, mn.predict_proba(X[:2]).round(3))

# Longitudinal data: GLS with a continuous-time AR(1) correlation within subjects
subj = np.repeat(np.arange(40), 5)
week = np.tile(np.arange(5.0), 40)
treat = (subj % 2).astype(float)
e = np.zeros(200)
for i in range(200):
    e[i] = (0.6 * e[i - 1] if week[i] > 0 else 0.0) + rng.normal()
y = 1.0 + 0.4 * week + 0.8 * treat + e
g = GLS(correlation="car1").fit(np.column_stack([week, treat]), y, subj, time=week)
print(g.coefficients, g.correlation_params, g.aic)
long = pl.DataFrame({"y": y, "week": week, "treat": treat, "id": subj})
print(long.select(ps.gls_summary("y", "week", "treat", group="id", time="week",
                                 correlation="car1").alias("s")).explode("s").unnest("s"))

# Mediation: how much of the treatment effect runs through the mediator?
x = rng.integers(0, 2, n).astype(float)
med = 0.5 * x + rng.normal(size=n)
out = 0.3 * x + 0.7 * med + rng.normal(size=n)
sob = Mediation(method="sobel").fit(out, med, x)
print(sob.acme, sob.ade, sob.prop_mediated, sob.effects()["acme"]["p_value"])
mdf = pl.DataFrame({"y": out, "m": med, "x": x})
print(mdf.select(ps.mediate_summary("y", "m", "x", n_sims=200).alias("s")).explode("s").unnest("s"))
```

### Example 23: Per-group ordinal checks, continuation ratio, GLS structures, mediation (0.14.0)

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import GLS, ContinuationRatio, Logistic, Ordinal

rng = np.random.default_rng(23)
n = 600
dose = rng.uniform(0, 3, n)
age = rng.normal(50, 10, n)
latent = 0.9 * dose + 0.03 * (age - 50) + rng.logistic(size=n)
stage = np.array(["none", "mild", "severe"])[np.digitize(latent, [1.0, 2.5])]
df = pl.DataFrame({"site": np.repeat(["A", "B"], n // 2), "stage": stage, "dose": dose, "age": age})
df = df.with_columns(pl.col("stage").cast(pl.Enum(["none", "mild", "severe"])))

# One proportional-odds fit and PO score test per site
per_site = df.group_by("site").agg(
    ps.ordinal("stage", "dose", "age").alias("fit"),
    ps.ordinal_po_test("stage", "dose", "age").alias("po"),
).sort("site")
print(per_site.select(pl.col("fit").struct.field("coefficients"),
                      pl.col("po").struct.field("p_value")))

# Per-row predicted median stage (code scale 0..2) with limits, refit within each site
q = df.with_columns(ps.ordinal_predict("stage", "dose", "age", type="quantile", q=0.5)
                    .over("site").alias("p")).unnest("p")
print(q.select("site", "ordinal_predict_prediction", "ordinal_predict_lower").head(3))

# Two levels: Ordinal == Logistic (same slopes and intercept; polr threshold = -intercept)
yb = (stage != "none").astype(float)
X = np.column_stack([dose, age])
o2, lg = Ordinal().fit(X, yb), Logistic().fit(X, yb)
assert np.allclose(o2.coefficients, lg.coefficients, atol=1e-6)
assert np.isclose(o2.intercepts[0], lg.intercept, atol=1e-6) and o2.thresholds[0] == -o2.intercepts[0]

# Continuation ratio with a cohort-specific dose slope (stages reached in sequence)
cr = ContinuationRatio(cohort_specific=[0]).fit(X, list(stage), levels=["none", "mild", "severe"])
print(cr.terms)            # ['Intercept', 'cohort=y>=mild', 'x1', 'x2', 'x1:cohort=y>=mild']
print(cr.p_values[-1])     # does the dose effect differ between transitions?
print(df.select(ps.continuation_ratio_summary("stage", "dose", "age", cohort_specific=[0])
                .alias("s")).explode("s").unnest("s"))

# GLS: compare correlation structures by AIC (REML, same fixed effects), unequal variances by arm
ids, visits = 60, 4
subj = np.repeat(np.arange(ids), visits)
week = np.tile([0.0, 1.0, 2.0, 4.0], ids)           # irregular visit times -> car1
arm = np.where(subj % 2 == 0, "ctrl", "trt")
e = np.zeros(ids * visits)
for i in range(ids * visits):
    e[i] = (0.7 ** (week[i] - week[i - 1]) * e[i - 1] if week[i] > 0 else 0) + rng.normal()
y = 2 + 0.5 * week + 1.0 * (arm == "trt") + e * np.where(arm == "trt", 1.5, 1.0)
long = pl.DataFrame({"y": y, "week": week, "trt": (arm == "trt").astype(float),
                     "arm": arm, "id": subj})
for corr in ["independent", "compound_symmetry", "car1"]:
    f = long.select(ps.gls("y", "week", "trt", group="id", time="week", correlation=corr,
                           variance="ident", variance_covariate="arm").alias("f"))["f"][0]
    print(corr, round(f["aic"], 2), f["correlation_params"], f["variance_params"])
pred = long.with_columns(ps.gls_predict("y", "week", "trt", group="id", time="week",
                                        correlation="car1").alias("p")).unnest("p")
print(pred.select("gls_predict_prediction", "gls_predict_lower", "gls_predict_upper").head(2))
g = GLS(correlation="car1").fit(long.select("week", "trt").to_numpy(), y, subj, time=week)
print(g.var_cov_intervals()["correlation"], g.residuals("normalized")[:3])

# Mediation per group with a covariate: BCa bootstrap, and a continuous-treatment contrast
mdf = pl.DataFrame({"grp": np.repeat(["g1", "g2"], 200), "x": rng.uniform(0, 2, 400),
                    "c": rng.normal(size=400)})
mdf = mdf.with_columns((0.6 * pl.col("x") + 0.3 * pl.col("c") + pl.Series(rng.normal(size=400)))
                       .alias("m"))
mdf = mdf.with_columns((0.2 * pl.col("x") + 0.8 * pl.col("m") + pl.Series(rng.normal(size=400)))
                       .alias("y"))
res = mdf.group_by("grp").agg(
    ps.mediate("y", "m", "x", "c", boot_ci="bca", n_sims=300, treat_value=2.0,
               control_value=0.0).alias("med")).sort("grp")
print(res.select("grp", pl.col("med").struct.field("acme", "acme_ci_lower", "acme_ci_upper",
                                                   "prop_mediated")))
```

### Example 24: Restricted cubic splines, Terms, Box-Cox and areg (0.14.0)

```python
import numpy as np
import polars as pl
import polars_statistics as ps
from polars_statistics import Areg

rng = np.random.default_rng(5)
n = 400
df = pl.DataFrame({
    "site": rng.choice(["a", "b"], n),
    "age": rng.uniform(20, 80, n),
    "sex": rng.integers(0, 2, n).astype(float),
    "bmi": rng.normal(27, 4, n),
})
df = df.with_columns(
    (120 + 10 * (pl.col("age") / 30).sin() + 4 * pl.col("sex")
     + 0.8 * (pl.col("bmi") - 30).clip(lower_bound=0)
     + pl.Series(rng.normal(0, 3, n))).alias("sbp")
)

# rms-style model: age as a 4-knot restricted cubic spline, bmi as a linear spline
fit = df.select(ps.ols_formula("sbp ~ rcs(age, 4) + sex + lsp(bmi, c(30))").alias("m"))
print(fit["m"][0]["coefficients"])          # age, age', age'', sex, bmi, bmi'

# knots are placed per group, just like poly() centring
per_site = df.group_by("site").agg(ps.ols_formula("sbp ~ rcs(age, 4) + sex").alias("m"))
knots = df.group_by("site").agg(ps.rcs_knots("age", 4).alias("knots"))

# Terms: which columns belong to which term -> per-term ANOVA (3 df for age)
t = ps.terms("sbp ~ rcs(age, 4) + sex")
print(t["age"].columns, t["age"].nonlinear_columns)      # (0, 1, 2) (1, 2)
tab = df.select(ps.anova_table(t.response, *t.exprs, **t.anova_kwargs()).alias("a"))["a"][0]
print(tab["term"], tab["df"])

# evaluate the training spline on new data with frozen knots
k = df.select(ps.rcs_knots("age", 4))["age"][0].to_list()
new = pl.DataFrame({"age": [25.0, 50.0, 75.0]})
print(new.select(ps.rcs("age", knots=k).struct.unnest()))

# Box-Cox profile for a positive response, transform, smearing back
y = np.exp(0.5 + 0.02 * df["age"].to_numpy() + rng.normal(0, 0.3, n))
dfy = df.with_columns(pl.Series("y", y))
bc = dfy.select(ps.box_cox("y", "age", "sex").alias("bc"))["bc"][0]
print(round(bc["lambda"], 2), bc["ci_lower"], bc["ci_upper"])    # lambda near 0: log
X = np.column_stack([np.ones(n), dfy["age"].to_numpy(), dfy["sex"].to_numpy()])
beta, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
lp = X @ beta
mean_y = pl.DataFrame({"lp": lp, "r": np.log(y) - lp}).select(
    ps.smearing_estimate("lp", "r", "log").alias("mean_y")
)

# areg: optimal transformations of both sides (Hmisc::areg)
a = Areg(nk=4, x_types=["s", "l"]).fit(dfy.select("age", "sex").to_numpy(), y)
print(round(a.r_squared, 3), a.x_df, a.y_df)
back = a.inverse_y(a.linear_predictors[:5])               # back to the y scale
```

## Gotchas / Notes

**Intercept kwarg deprecation.** Use `add_intercept=True/False` in all new code. The old parameter name emits `FutureWarning` at runtime. Both names are accepted for backward compatibility, but `add_intercept=` is the current name.

**WLS has a 3-argument fit.** The PyModel `WLS.fit` method takes three positional arguments: `fit(x, y, weights)`. Weights are required. In the expression API, the weights column comes before the feature columns: `ps.wls(y, weights, *x, ...)`.

**Quantile PyModel uses `max_iterations`/`tolerance`, not `max_iter`/`tol`.** This is the only PyModel that uses these longer names. `Quantile(max_iterations=200, tolerance=1e-8)` is correct; `max_iter` will raise `TypeError`.

**`ps.isotonic` takes a single x column, not varargs.** `ps.isotonic(y, x, increasing=True)` — pass one feature column. The PyModel `Isotonic.fit(x, y)` also takes 1-D arrays. Use `Isotonic.fit_2d` / `predict_2d` for 2-D input.

**`Aid.classify(y)` not `Aid.fit(y)`.** The demand-classification model uses `.classify()` instead of the universal `.fit()`. The result is an `AidResult` object.

**`ps.aid` expression has no `ic=` kwarg.** The expression form `ps.aid(y, intermittent_threshold=0.3, detect_anomalies=True)` does not expose the information criterion. Use the PyModel `Aid(ic="bic")` if you need to control IC.

**`isotonic_predict` has no interval= parameter** (a step function with no parametric uncertainty; `lower`/`upper` are NaN). `quantile_predict` gives intervals only with `interval="confidence"` (0.11.0).

**`na_action=` (0.11.0) on `OLS`, `WLS`, `Ridge`, `ElasticNet`, `Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`, `Gamma`, `Tweedie`.** NaN rows of `X`/`y` are omitted by default (`None` = `"omit"`, R `na.omit`; per-row accessors have the complete-case length). `"exclude"` (R `na.exclude`) pads `residuals` / `fitted_values` (and GLM deviance/pearson/working residuals) to the input length with NaN; `"fail"` raises; `"pass"` hands NaN to the solver. `.na_action` and `.n_na_removed` report it. With row-aligned `weights` / `offset` (always for `WLS`) NaN rows cannot be dropped: that raises. Expressions keep `null_policy` instead.

**`lm_dynamic_predict` lower/upper are NaN unless `interval=` is set (0.11.0).** `interval="confidence"` or `"prediction"` fills them, as `LmDynamic.predict_interval`.

**`ps.wls` (expression) — weights position.** The argument order is `ps.wls(y, weights, *x, ...)` — weights comes second (before feature columns). This is different from `ps.ols(y, *x, ...)` where features immediately follow the target.

**`ps.high_leverage_points` takes no y argument.** `ps.high_leverage_points(*x, threshold=None, add_intercept=True)` — only feature columns, no target.

**`GLMM` is PyModel-only — no expression form.** Use `GLMM().gaussian(...).fit(x, y, group)` directly.

**`negative_binomial_formula` has a `theta=` kwarg.** `ps.negative_binomial_formula(formula, theta=None, add_intercept=None, ...)` — the theta dispersion parameter is exposed, unlike simpler formula variants.

**`ps.logistic_regression` (expression) vs `ps.logistic` (expression).** `logistic` is the lower-level IRLS GLM; `logistic_regression` is the sklearn-style wrapper with `penalty=`, `C=`, `threshold=`. For most use cases, prefer `ps.logistic`.

**`MomentAccumulator` for streaming OLS.** Push rows one at a time with `.push_row(x_row, y)`, then call `OLS().fit_from_accumulator(acc)` or `Ridge().fit_from_accumulator(acc)` to get the fitted model. Merge accumulators from parallel streams with `.merge(other)`.

**Ridge `lambda_ > 0` gives sandwich SEs with no t-test.** `Ridge.std_errors`/`.intercept_std_error` are always populated (a sandwich-estimator SE), but `.p_values`/`.t_statistics` are `None` whenever `lambda_ > 0` — a t-test on shrunken coefficients is not statistically valid. At `lambda_ == 0`, `Ridge` delegates fully to `OLS` semantics (full inference).

**RANSAC statistics describe the inlier-only OLS fit, not the whole sample.** Since anofox-regression 0.5.14, `RANSAC.r_squared`, `.n_observations`, `.adj_r_squared`, `.mse`, `.rmse`, `.f_statistic`/`.f_pvalue`, `.aic`/`.bic`/`.log_likelihood` are all computed on the inlier rows only (`n_observations == n_inliers`), matching `R summary(lm(y[inliers] ~ x[inliers]))`. Use `RANSAC.inlier_fit()` to get the equivalent standalone `OLS` object.

**Tweedie `aic`/`bic` are `NaN` for non-closed-form `var_power`.** Only `var_power` in `{0.0, 1.0, 2.0, 3.0}` (Gaussian, Poisson, Gamma, inverse-Gaussian) has a closed-form density for computing the log-likelihood-based `aic`/`bic`. The **default** `var_power=1.5` has no closed-form density and reports `NaN` for both — this is expected, not a bug. `coefficients`, `std_errors`, and `p_values` are unaffected.

**NegativeBinomial SEs use dispersion 1 by default.** `estimate_dispersion=False` (the default) matches the historical behaviour — standard errors assume dispersion exactly 1. Pass `estimate_dispersion=True` to get Pearson-dispersion-corrected SEs (`NegativeBinomial.dispersion` exposes the estimated value), matching R `summary.glm(negative.binomial(theta))`.

**Linear-solver `log_likelihood`/`aic`/`bic` now equal R's `logLik.lm`.** `OLS`/`WLS`/`Ridge` (at `lambda_ == 0`) report the exact R-matching Gaussian log-likelihood and its AIC/BIC since anofox-regression 0.5.14 — a previous constant-offset discrepancy is gone, but code that pinned the old numeric values will need updating.

**No-intercept R² uses the uncentred TSS.** For `OLS`/`WLS` fit without an intercept (`add_intercept=False`), `r_squared`/`adj_r_squared`/`f_statistic` are computed against the uncentred total sum of squares (`sum(y^2)`, not `sum((y - mean(y))^2)`), matching R's `lm(y ~ x - 1)` convention. This also affects any constant-column input that aliases to the intercept term.

**GLMM Poisson/binomial `log_likelihood` includes the saturated term.** `GLMM.log_likelihood` for non-Gaussian families matches `lme4`'s deviance-based log-likelihood (includes the saturated-model term), not a raw sum of per-observation log-densities.

**Huber/RANSAC inference is PyModel-only — no expression form.** `compute_inference`/`confidence_level` and the inference getters exist only on the `Huber`/`RANSAC` PyModel classes. `ps.huber(...)` (the expression) does not expose them.

**Rust `rlib` callers: new NegBin/RLS options arrive via additive `*_fit_with` functions.** If you consume `polars-statistics` as a Rust `rlib` (not through Python), `estimate_dispersion` and `initial_p_diagonal` are reachable through new `negative_binomial_fit_with`/`rls_fit_with` (and their `_summary`/`_predict` counterparts), which take an additional named kwargs struct. Every pre-existing `pub fn *_fit` signature is unchanged — this is purely additive.

### v0.14.0 notes (splines, Terms, Box-Cox, areg)

- `ps.rcs(x, n_knots)` has a fixed width (`n_knots - 1` columns). With too few distinct
  values R silently places fewer knots; `ps.rcs` raises and names the count that works
  (`ps.rcs_knots` shows R's knots).
- Data-driven knots are computed per group / per frame. To score new data with the training
  spline, pass `knots=` (from `ps.rcs_knots` / `ps.bspline_knots`).
- `ps.bspline` is scikit-learn's `SplineTransformer`, not R's `splines::bs`. The formula term
  `bs()` drops the bias column by default (the model has an intercept).
- (0.15.0) Spline terms can be part of two-way interactions (`rcs(x, 4) * z`, `%ia%`). A
  repeated term is kept once, as in R; two different terms with one name raise.
- (0.15.0) `wald_anova` / `fastbw` need every interaction's main effects in the formula. A
  plain `x:z` next to `rcs(x, 4)` multiplies the raw `x` only and is rejected; write
  `rcs(x, 4):z`. A `bs()` term has no linear column, so it gets no `Nonlinear` row.
- (0.15.0) `rms_summary` / `rms_contrast` / `rms_predict` place spline knots and `datadist`
  limits on each group's data; freeze knots with `Terms.with_knots(train)`. Logistic effects
  are on the log-odds scale (`ratio` gives odds ratios). `poly()` / `bs()` / `I()` terms are
  not supported there.
- `smearing_estimate` takes only named inverse transforms (log, box_cox, sqrt, identity), not
  a Python callable.

### v0.14.0 notes (ordinal, multinomial, GLS, mediation)

All 0.14.0 additions are new classes and expressions; no existing output changed.

**Ordinal sign convention.** `Ordinal` / `ps.ordinal` report `rms::orm`'s parametrisation,
`P(Y >= y_{j+1}) = F(alpha_j + x'b)`, with decreasing `intercepts`: a positive coefficient means
higher levels are more likely. `MASS::polr` (and `ordinal::clm`) write
`logit P(Y <= y_j) = zeta_j - x'b`: the same coefficients, thresholds `zeta = -alpha`. Compare
with polr's `zeta` through `thresholds`, never `intercepts`. `ordinal_summary` rows
`"y>=<label>"` are the orm intercepts.

**Level order.** Expressions: numeric outcomes use their sorted distinct values; `pl.String` is
ordered lexicographically ("high" < "low" < "medium"!); `pl.Enum` uses its category order — cast
to `pl.Enum([...])` for meaningful string levels. A plain `pl.Categorical` follows its physical
codes (first appearance): cast it to `pl.Enum` too. Classes: `y` is numeric or a list / array of
string labels (sorted unless `levels=[...]` gives the order, lowest first). For string outcomes
`.levels` / the `levels` field are the codes `0..k-1` and `labels` the strings, so
`type="mean"` / `"quantile"` predictions are on the code scale.

**Ordinal predictions ignore the offset.** `ps.ordinal_predict` / `ordinal_predict_proba` fit
with `offset=` but predict `x'b` without it; `Ordinal.predict*` take no offset either.
`ordinal_po_test` (score test, `df = len(columns) * (k - 2)`) is dense in the number of levels —
keep it to a modest `k`. `ContinuationRatio` needs at least three levels.

**Continuation-ratio sign is the opposite of `Ordinal`'s.** It models
`logit P(Y = y_j | Y >= y_j)` (stopping at stage j), so a predictor that pushes towards higher
stages gets a *negative* coefficient, while `Ordinal` gives it a positive one. Its `terms` and
the `*_summary` rows of all the 0.14.0 expressions name predictors positionally (`x1..xp`), not
by column name.

**Multinomial has no standard errors.** `MultinomialLogistic` fits sklearn's penalized
objective (default `C=1.0`, i.e. ridge-penalized; `l1_ratio` mixes in lasso); use
`C=float("inf")` for the maximum-likelihood fit that `nnet::multinom` gives. Upstream reports
no SEs / p-values for either, so for inference on a coefficient fit nested models and compare
`log_likelihood` (LR test), or bootstrap. Two classes give one coefficient row (log-odds of the
second class); `K >= 3` give `K` rows centred to sum to zero across classes (only differences
are identified — `nnet::multinom`'s are `row_k - row_0`).

**GLS correlation and variance options.** `correlation=` `"independent"`, `"compound_symmetry"`
(`corCompSymm`), `"ar1"` (`corAR1`, integer `time`), `"car1"` (`corCAR1`, any `time`),
`"exponential"` / `"gaussian"` / `"linear"` / `"spherical"` (`corExp` / `corGaus` / `corLin` /
`corSpher`; `nugget=True` adds a nugget) or `"unstructured"` (`corSymm`). `variance=`
`"ident"` (`varIdent`, strata in `variance_covariate`, first row's stratum is the reference),
`"power"` (`varPower`, `|v|^delta`) or `"exponential"` (`varExp`, `exp(delta v)`) with `v` =
`variance_covariate`. Without `time`, positions are the row order within each group — sort
by subject and time first. Use `method="ml"` before comparing different fixed effects by LR /
AIC; REML (default) for comparing correlation structures. `group=` defines the correlated
blocks; an outer `group_by` / `.over()` fits whole separate models.

**Mediation inference options.** `method="bootstrap"` (case resampling, `boot_ci="percentile"`
or `"bca"`), `"quasi_bayesian"` (`mediate`'s default Monte Carlo from the coefficient
sampling distribution) or `"sobel"` (delta method — instant, and the only method that fills
`*_statistic`; the others leave it NaN). Bootstrap refits both OLS models `n_sims` times per
group. Intervals use the library's own seeded generator (`seed=42`), so they match R only
within simulation error; point estimates match exactly. `treat_value` / `control_value` set
the contrast for a continuous treatment. Linear mediator and outcome models only; no
treatment-mediator interaction.

### v0.11.0 notes

All 0.11.0 additions are additive: existing outputs keep their fields and order, new fields
are appended, and every new kwarg defaults to the 0.10 behaviour. See CHANGELOG.md
`[Unreleased]` for the full list.

**GLM `vcov()` is a method; on CoxPH/AFT/PenalizedGLM/GLMM `vcov` is a property.** The classic
GLM classes, `LogisticRegression`, `Ridge`, `OLS`/`WLS` and `ALM` use `m.vcov()`; `CoxPH.vcov`,
`AFT.vcov`, `PenalizedGLM.vcov` and `GLMM.vcov` are attributes. GLM `vcov()` is `None` when
the model was fit with `compute_inference=False`.

**GLM `cluster_vcov` needs `y` and defaults to `"hc0"`.** `m.cluster_vcov(x, y, clusters)`
(`sandwich::vcovCL(glm)`), unlike the linear models' `cluster_vcov(x, clusters)` (default
`"hc1"`); HC2/HC3 raise for GLMs. `AFT.cluster_vcov` defaults to `cadjust=False`
(`survreg(cluster =)`), and `CoxPH.robust_vcov(clusters)` is `coxph(cluster =)`; pass
`np.arange(n)` for `robust = TRUE`.

**Prediction offsets are not remembered.** `predict*(x, offset=None)` uses offset 0 for the new
rows, not the training offset. Pass `offset=np.log(exposure_new)` for rate models.

**Binomial `weights=` are numbers of trials.** With `weights=` on `Logistic`/`Probit`/`Cloglog`,
`y` is the proportion of successes (R `glm(cbind(s, f) ~ x)`), not a 0/1 vector.
`NegativeBinomial.fit` takes `offset=` but no `weights=`.

**`lr_test(reduced)` compares two fitted models of the same class and data.** `reduced` must be a
fitted model nested in `self`; `model_lr_test()` tests against the intercept-only model. Use
`ps.lr_test(y, reduced=[...], full=[...], family=...)` for the expression form and
`ps.wald_test(beta, vcov, contrast)` (plain function, returns a dict) for linear hypotheses on
any coefficient vector with any covariance, e.g. a cluster-robust one.

**`na_action` is a PyModel option; expressions keep `null_policy`.** `"exclude"` pads
`residuals`/`fitted_values` with NaN back to the input length; `"omit"` (default) returns
complete-case lengths. With row-aligned `weights`/`offset` (always for `WLS`) a NaN row raises
`ValueError` instead of being dropped.

**`ps.quantile_summary` keeps NaN standard errors by default.** Pass `se="iid"`, `"nid"` or
`"boot"` (quantreg `summary.rq`); `ps.quantile_predict` needs `interval="confidence"` (no
`"prediction"` interval). Both need `alpha=0`. `Quantile.predict_interval` needs
`.inference()` to have been called first.

**`GLMM(n_agq=0)` is still the default and is NOT `glmer()`'s default.** `n_agq=0` is the
PIRLS Laplace fit (`glmer(nAGQ = 0)`); pass `n_agq=1` to reproduce `glmer()`, or `n_agq>1` for
adaptive Gauss-Hermite quadrature (scalar random intercept and a single grouping factor only).
`GLMM.pearson_residuals` are not divided by sigma (unlike lme4 for Gaussian LMMs).

**`ps.logistic_regression(compute_inference=False)` is the default.** The trailing inference
fields (`std_errors`, `z_values`, `p_values`, `conf_interval_lower/upper`,
`intercept_std_error`, `intercept_p_value`) are empty / NaN unless `compute_inference=True`.

**`lambda_scaling="glmnet"` changes the meaning of `lambda_`.** It matches glmnet's objective
with `standardize = FALSE`, so `lambda_` values from `cv.glmnet` carry over; the default
`"raw"` keeps the 0.10 scale. The `ridge*`/`elastic_net*`/`lasso*` expressions' `max_iter=` /
`tol=` default to the engine default, not the `ElasticNet` class's `1000` / `1e-4`.

**Cox model conventions.** `CoxPH` has no intercept; `predict_linear` / `ps.coxph_predict(type="lp")`
are uncentred `x'b` (R `predict(type = "lp")` centres them). `lr_test`, `wald_test`, `score_test`
are float statistics with `lr_p_value`, `wald_p_value`, `score_p_value`. `ps.coxph_predict`
with `type="survival"` needs `t=`. `calibrate_cph` (rms) is not exposed.

**Survival `event` coding.** `event` is boolean or 0/1 for `AFT`, `CoxPH`, the `coxph*` / `aft*`
expressions, `ps.kaplan_meier` and `ps.log_rank`; R's 1/2 `Surv` coding is rejected by AFT.
`ps.aft_summary(cluster=)` names slope rows `x1..xp` (not the column names).

### v0.10.0 behaviour changes (anofox-regression 0.5.22 -> 0.12.2)

Code that pinned numbers from 0.9.x or earlier can see different values. Every change below is
validated against R or scikit-learn; see CHANGELOG.md "Behaviour changes" for the full list.

**Elastic net was wrong before 0.10.** `ElasticNet` / `ps.elastic_net` / `ps.lasso` (and their
`_summary`/`_predict`/`_formula*` variants) previously returned a soft-thresholded ridge fit,
not the elastic-net solution. They now use coordinate descent, so coefficients change for
every fit with `alpha > 0` and `lambda_ > 0`. Re-run anything tuned on the old output.

**`PenalizedGLM.model_info["model_type"]` is `"glm"`** (was `"penalized_glm"`); `family` and
`link` are unchanged. Update any dispatch on that string. `PenalizedGLM.vcov` no longer
applies the dispersion twice for Gamma, Tweedie and quasi-Poisson: it now equals
`vcov(glm)` and `sqrt(diag(vcov)) == std_errors`.

**`ps.condition_number`'s `severity` uses the scaled Belsley-Kuh-Welsch index.** The label
(`"WellConditioned"`/`"Moderate"`/`"High"`/`"Severe"`) is computed from the condition
indices of the column-scaled design, so it no longer flags a design just because columns are
on very different scales. The `condition_number` field itself is still the raw κ(X): a frame
with one column in thousands can report `condition_number` ≈ 1000 and `severity`
`"WellConditioned"` together. Judge collinearity by `severity` / `condition_indices`, not by
comparing `condition_number` to 30/100/1000.

**PyModels drop NaN rows in `fit`, like R's `na.omit`.** Previously OLS and the GLMs raised
on NaN and Ridge returned NaN coefficients. Now rows with NaN in `X` or `y` are dropped:
`n_observations`, `residuals` and `fitted_values` cover the complete cases only (so they can
be shorter than the input), and `predict` returns NaN for rows of `x` that contain NaN.
Infinite values still raise `ValueError`. The Polars expressions are unchanged and keep
following `null_policy`.

**`Poisson` standard errors use dispersion 1**, as `glm(family = poisson)`. Earlier releases
used quasi-Poisson SEs for overdispersed fits; ask for them explicitly with
`Poisson(estimate_dispersion=True)`.

**GLM convergence tolerance is `1e-8`.** `NegativeBinomial`, `Probit`, `Cloglog` and `Tweedie`
(including its `.gaussian`/`.gamma`/`.inverse_gaussian` factories) now default to `tol=1e-8`,
R's `glm.control` epsilon (was `1e-6`), so a PyModel and its expression converge to the same
point. Default GLM fits can change in the 5th-6th significant digit.

**`PSpline` is mgcv's `s(x, bs = "ps")`**, so fitted values change; `lambda_` now reports the
GCV-selected smoothing parameter (mgcv `sp`).

**`LmDynamic` / `ps.lm_dynamic` consider all predictors.** Earlier releases used only the first
six, with real LOWESS smoothing missing. The default `max_models` is now `4096` (was 64, which
made fits with 7 or more predictors fail); with p predictors all 2^p subsets are candidates, so
p > 12 needs a larger `max_models` or raises `ValueError`.

**Other upstream fixes that move numbers:** collinear GLM columns are aliased; the null
deviance honours offset, intercept and prior weights; binomial AIC/BIC with trial weights
include the binomial coefficient; Quantile `pseudo_r_squared` uses the weights and the right
null model; WLS with zero weights uses the right residual df; the generalized VIF is the
Fox-Monette GVIF; PLS `explained_variance_ratio` is no longer always `1/ncomp`; BLS/NNLS are
correct with non-zero bounds or an intercept; `ALM`, `BayesianRidge`/`ARD`, `RANSAC` and
`TheilSen` subsampling follow `greybox` / scikit-learn; p-values below ~1e-16 no longer
underflow to 0.

### v0.10.0 new-surface gotchas

**`predict_se(interval="prediction")` is linear-model only.** OLS, WLS and Ridge support it;
every GLM raises `ValueError` — use the default `interval="confidence"`. GLM results have
`df = inf` (normal quantile) and `residual_scale = None`.

**`se=True` exists only on seven predict expressions** (`ols_predict`, `wls_predict`,
`logistic_predict`, `poisson_predict`, `tweedie_predict`, `probit_predict`, `cloglog_predict`).
The field is named after the prefix (`<name>_se`, default `ols_se`, `logistic_se`, ...). The
formula predict variants and the other `*_predict` expressions do not take `se=`.

**Every covariance matrix from `vcov`/`hc_vcov`/`cluster_vcov` is intercept-first**, so the
feature SEs are `np.sqrt(np.diag(v))[1:]` when the model has an intercept. `cluster_vcov`
takes integer cluster codes (any labels, not necessarily 0-based); a float array raises
`ValueError` — convert string or float labels first (e.g. `np.unique(labels, return_inverse=True)[1]`).

**Exact LOO is OLS/WLS only; GLMs get the one-step approximation.** In `augment` output
`loo_residual`/`loo_fitted` are all-NaN for GLMs and `approx_loo_*` are all-NaN for OLS/WLS.
Rows with leverage 1 get NaN LOO values. `press` exists on OLS/WLS; `Ridge.loo` is the ridge
equivalent.

**`ps.nested_f_test` needs `reduced` nested in `full`.** Pass Python lists (a bare string
raises `TypeError`; an empty `full` raises `ValueError`). When `reduced` is not a subset of
`full` the result is a NaN `f_statistic` with null `df1`/`df2`, not an error.

**`ps.anova_table` supports types I and II only** (`anova_type="III"` raises `ValueError`).
Type II is `car::Anova(type = 2)` for models without interactions. Group dummy columns of one
factor into one term with `terms=[[0], [1, 2], ...]` (0-based column indices of `*x`); a
`terms` list that does not cover every column exactly once is a `ComputeError` at evaluation.

**`ps.detect_separation` vs `ps.check_binary_separation`.** The older per-predictor check
misses separation by a combination of predictors; `detect_separation` is the exact LP check.
The sign of a diverging intercept is not identified when the classes are balanced, so read
`infinite` for which coefficients diverge, not for the exact sign of the intercept.

### Penalized GLM / AFT: new-surface gotchas

**Priors are plain data, not a Python class.** `priors=` on `penalized_glm`/`penalized_glm_summary`/`penalized_glm_formula*`, `AFT`, and `aft`/`aft_summary`/`aft_formula*` accepts a sequence of `None`/`"flat"`, a `(kind, loc, scale)` tuple/list (or `(kind,)`/`(kind, loc)`), or a dict `{"kind", "loc", "scale"}` — `kind` is `"flat"`, `"normal"`, or `"laplace"`. A **leading** entry is optional and applies to the intercept, so `priors` may have `p` entries (one per feature) or `p + 1` entries (intercept first). `"normal"` is a ridge-like L2 prior; `"laplace"` is an L1 prior that can proximal-soft-threshold a coefficient to exactly `0.0` with `NaN` in its `std_errors`/`ci_lower`/`ci_upper` (no curvature SE for an inactive L1 coefficient).

**`offset=` is a column on the link scale, not a formula term.** `penalized_glm`'s `offset` (and `penalized_glm_summary`/`penalized_glm_predict`/`penalized_glm_formula*`) is a plain column/expression added to the linear predictor (e.g. `log(exposure)` precomputed yourself) — R's formula `offset()` syntax is **not** parsed by `penalized_glm_formula`; pass the offset as a separate argument. A null offset always produces a `NaN` prediction from `penalized_glm_predict`, regardless of `null_policy`.

**Poisson dispersion is fixed at `1.0` unless `estimate_dispersion=True` (Poisson only).** Matches R's `glm(family = poisson)` default. Pass `estimate_dispersion=True` to scale the covariance by the Pearson chi2/df dispersion estimate (R's `quasipoisson`) — every other family rejects this option with `ValueError` at build/construction time (Gamma and Tweedie always use their own Pearson-dispersion rule). Since 0.10.0 the plain `Poisson` PyModel has the same option (`Poisson(estimate_dispersion=True)`, `.dispersion` getter).

**`penalized_glm_summary`'s `statistic` is a Wald z (normal reference), not R's t.** R's `summary.glm` uses a t-reference for estimated-dispersion families (Gamma, Tweedie, quasipoisson); this library always reports the normal-reference Wald statistic/p-value for `penalized_glm_summary`, even for those families.

**`vcov` is scaled so `sqrt(diag(vcov)) == std_errors`, on both `PenalizedGLM` and `AFT`.** Matches R's `vcov(glm(...))` convention (for `NegativeBinomial`'s `theta` is a dispersion-unrelated shape parameter, so its scale factor is `1.0`, not `dispersion()`).

**AFT `event` must be boolean or 0/1 — R's 1/2 coding is rejected.** `aft`/`aft_summary`/`aft_predict_*`/`AFT.fit` accept a Boolean column/array directly, or a numeric column/array containing **only** `0`/`1`. Any other value (including R `survival::Surv`'s `1`/`2` censoring code) fails the whole fit rather than being silently misread — on the expression layer this is an all-`NaN` struct; on the `AFT` PyModel it is a `ValueError`. `time` must be strictly positive; a null `time` or a null `event` drops that row from the **fit**, but under `null_policy="drop_y_zero_x"` the four `aft_predict_*` expressions still **predict** that row (unlike `penalized_glm`'s `offset`, `event` is fit-only data, not required predict-input).

**`aft_predict_*` `lower`/`upper` are always `NaN`.** `FittedAft` has no interval-prediction method upstream, so only the point `*_prediction` field is populated. `penalized_glm_predict` fills `lower`/`upper` only with `interval="confidence"` (0.11.0; Wald, using the `vcov_type` covariance); without it they are `NaN`.

**Use `tol=1e-10` on `AFT`/`aft*` to reproduce R `survival::survreg` to 1e-6.** The library's convergence tolerance defaults (`tol=1e-9` on the expression, `tol=1e-9` on the `AFT` constructor) are already tight; the plan's own R-reference tests tighten further to `tol=1e-10` to match `survreg`'s coefficients/scale to 1e-6 and log-likelihoods to 1e-7.

**Full `vcov`/`information` are PyModel-only.** `PenalizedGLM.vcov`/`.information` and `AFT.vcov`/`.information` expose the full covariance/information matrices; no expression returns them (`penalized_glm_summary`/`aft_summary` return only the diagonal-derived `std_error`/`ci_lower`/`ci_upper` per term).

### New-surface gotchas (0.8.0: augment, model_info, GLMM, alias_tolerance, eb_shrink)

**`GLMM.nb_theta` is distinct from `NegativeBinomial.theta_estimated`.** `GLMM.nb_theta` is
the mixed-model negative-binomial dispersion parameter and is `None` for every
non-negative-binomial GLMM family (`gaussian`, `poisson`, `binomial`, `gamma`, `tweedie`).
The plain (non-mixed) `NegativeBinomial` PyModel's dispersion getter is named
`theta_estimated`, not `nb_theta` — the two getters live on different classes and are not
interchangeable.

**`augment`/`.augment()` needs the training data again, and resolves its own
`residual_type` default.** Unlike `.predict(x)`, both the expression `ps.augment(y, *x, ...)`
and every PyModel's `.augment(x, y, residual_type=None)` method require the same `x`/`y` the
model was fit on (or will be fit on, for the expression) — passing new, unseen data computes
diagnostics for a different fit, not out-of-sample diagnostics for the existing one. When
`residual_type` is left `None`, both layers resolve it themselves: `"response"` for
`ols`/`wls`, `"deviance"` for every GLM (matching R's `broom::augment`) — the resolved value is
always reported back in the PyModel dict's `resid_type` key (the third key, after `residual`; the expression's Python
builder resolves the default before building the plugin call, so its type is the argument you
passed, with no implicit-default ambiguity).

**`alias_tolerance` moves R's aliasing threshold, not a solver tolerance.** `alias_tolerance`
(default `1e-7`, on `OLS`/`WLS` and their `ols`/`wls` family of expressions) is R `lm`'s
configurable rank-deficiency tolerance — it decides whether a later column within tolerance
of a linear combination of earlier kept columns gets a `NaN` coefficient (aliased). A
**smaller** `alias_tolerance` aliases *more* columns (stricter match required to alias); a
**larger** value aliases *fewer* (keeps borderline-collinear columns). It does not change
`max_iter`/`tol` IRLS convergence criteria on any GLM — those are separate kwargs.

**`eb_shrink` is row-aligned, and `i_squared` is Higgins-Thompson with a fixed `tau_squared`
denominator.** Every `eb_shrink` output row corresponds to one input row (`shrunken`,
`shrunken_se`, `weight` differ per row; `mu`/`mu_se`/`tau_squared`/`i_squared`/`q`/`n_groups`
are whole-sample scalars repeated on every row) — this is the opposite shape from the
post-hoc pairwise tests' one-row `List[Struct]` (`polars-statistics-anova`). `i_squared` is
always the Higgins-Thompson `I^2` definition (proportion of total variation from
between-group heterogeneity, computed from the *same* DerSimonian-Laird `tau_squared` used
for shrinkage) — it is not recomputed against a different heterogeneity estimator even when
`method="none"` or a fixed `tau_squared=` override is passed.

**`model_info["family"]` is `None` for estimators with no likelihood family.** `OLS`, `Ridge`,
`ElasticNet`, `WLS`, `RLS`, `BLS`, `Quantile`, `Huber`, `TheilSen`, `RANSAC`, `PLS`, `LARS`,
and other non-GLM linear solvers always report `family: None` in `model_info` — only
`model_type`/`link` are populated for those. GLM-family classes (`Logistic`, `Poisson`,
`NegativeBinomial`, `Tweedie`, `Probit`, `Cloglog`, `Gamma`, `LogisticRegression`,
`PenalizedGLM`, `GLMM`) report a non-`None` `family`.

### 0.5.19-0.5.21 upstream behaviour changes (anofox-regression bump)

**OLS/WLS alias the LATER collinear column, for every `solve_method` (0.5.21 #64).** Since this bump, `ps.ols`/`ps.wls`/`OLS`/`WLS` give a `NaN` coefficient to the **later** of two (or more) exactly collinear columns — matching R's `lm`'s `dqrdc2` convention — for `solve_method` in `{"qr", "svd", "cholesky"}` alike, and independent of column scaling (a scaled duplicate aliases exactly like an exact duplicate). Previously, `"svd"` silently returned a minimum-norm split with no `NaN` flag, and `"qr"` aliased the *earlier* column of a collinear pair.

**Every GLM `*_summary` now reports intercept inference (0.5.20 #66).** `logistic_summary`, `poisson_summary`, `negative_binomial_summary`, `tweedie_summary`, `probit_summary`, `cloglog_summary` (and the new `penalized_glm_summary`/`aft_summary`, whose intercept row this plan documents above) all report the intercept row's `std_error`/`statistic`/`p_value` — previously `NaN`. GLM Wald p-values are computed via the survival function, so they never underflow to exactly `0.0`.

**Tweedie / Gamma statistics are t-based (summary.glm convention, 0.5.20 #66).** `tweedie_summary` reports t-based statistics/p-values (t on the residual df, as R's `summary.glm`) for every row, where they previously could be `NaN`; the `Gamma` PyModel's `std_errors`/`p_values` gained the same t-based values. `Probit`'s standard errors now use `statrs`'s `erfc`/`erfc_inv` (full precision, matching R `summary.glm(binomial(link = "probit"))` exactly — previously off in the 5th digit).

**LARS aliases exactly collinear LATER columns (0.5.19 #62).** `LARS`/`LassoLars` now alias the **later** of two exactly collinear columns with a `NaN` coefficient (the fit equals the reduced model without it) instead of a platform-dependent result.

## See also

- polars-statistics-hypothesis-tests — t-tests, Mann-Whitney, Kruskal-Wallis, normality, TOST equivalence
- polars-statistics-anova — one-way, two-way, repeated-measures ANOVA, ICC
- polars-statistics-results — struct extraction, unnest, to_dict/summary, error handling
- polars-statistics-getting-started — install, model-selection matrix, sklearn migration table
