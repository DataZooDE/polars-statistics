# polars-statistics Skill Routing

This document maps representative user task-prompts to the correct polars-statistics skill.
Use it to verify that skill `description` fields route correctly and to calibrate future
description edits.

---

## Skill Descriptions (source of truth)

| Skill | `description` |
|-------|---------------|
| `polars-statistics-getting-started` | Get started with polars-statistics — install the package, understand the two API styles (expressions vs. PyModel classes), choose the right model with the decision matrix, and migrate from sklearn. |
| `polars-statistics-hypothesis-tests` | Use polars-statistics hypothesis tests — run one-sample / two-sample / paired t-tests, Mann-Whitney, Kruskal-Wallis, normality tests, correlation tests, chi-square, Fisher's exact, TOST equivalence tests, two-sample KS / Anderson-Darling k-sample / Cramér-von Mises / Epps-Singleton distribution tests, MMD, energy distance, effect sizes (Cohen's d, rank-biserial), Jarque-Bera normality, ACF/PACF, Ljung-Box/Box-Pierce and Durbin-Watson autocorrelation tests, Kaplan-Meier survival curves and the log-rank test, IID or block (stationary/circular/moving-block) bootstrap confidence intervals, or Diebold-Mariano / SPA / Model Confidence Set forecast comparison as Polars expressions. |
| `polars-statistics-anova` | Use polars-statistics ANOVA — run one-way ANOVA (Fisher or Welch), two-way ANOVA, repeated-measures ANOVA with Greenhouse-Geisser / Huynh-Feldt sphericity corrections, or intraclass correlation coefficient (ICC); follow up with post-hoc pairwise comparisons (Tukey HSD, pairwise t-tests with confidence intervals, Dunn's test) and p-value adjustment (p_adjust, including R's n = total number of hypotheses) as Polars expressions. |
| `polars-statistics-regression` | Use polars-statistics regression — fit OLS, Ridge, Lasso, Elastic Net, WLS, RLS, BLS, NNLS, Quantile, Huber, PLS, ALM, or any GLM (logistic, Poisson, Negative Binomial, Tweedie, Probit, Cloglog, penalized GLM with priors and offsets), AFT survival regression with censoring, or GLMM mixed models (including Negative Binomial/Gamma/Tweedie families with an offset), as Polars expressions or as PyModel classes; use R-style formulas with interactions and polynomial terms; get standard errors and p-values for Huber/RANSAC robust fits and GLMM fixed effects, or leverage/variance diagnostics for OLS/WLS/Ridge; get broom::augment-style per-observation diagnostics (augment) for any supported model, a model_info summary of what was fit, or empirical-Bayes shrinkage (eb_shrink) of noisy per-group estimates; get prediction standard errors (predict_se, se=True), robust HC and one/multi-way cluster covariance, nested F tests and Type I/II ANOVA tables, Breusch-Pagan/White heteroskedasticity tests, exact logistic separation detection, leave-one-out fits and PRESS, and partial-residual/added-variable diagnostics. |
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
| "Which forecasting models belong to the Model Confidence Set?" | `polars-statistics-hypothesis-tests` | CORRECT — "SPA / Model Confidence Set forecast comparison" explicit; `model_confidence_set` with `bootstrap_method`, `mcs_p_values`, `elimination_order` |
| "Why did my SPA p-values change after upgrading to 0.10?" | `polars-statistics-hypothesis-tests` | CORRECT — "SPA" explicit; the gotcha explains that `p_value_consistent` / `p_value_upper` were swapped before 0.10 |
| "MMD two-sample test with a fixed Gaussian bandwidth" | `polars-statistics-hypothesis-tests` | CORRECT — "MMD" explicit; `mmd_test(..., bandwidth=)` |
| "Kaplan-Meier survival curve per treatment arm with 95% CIs" | `polars-statistics-hypothesis-tests` | CORRECT — "Kaplan-Meier survival curves" explicit; `kaplan_meier(time, event, conf_type=)` in `group_by("arm")` (0.11.0) |
| "Log-rank test: does survival differ between the three groups?" | `polars-statistics-hypothesis-tests` | CORRECT — "the log-rank test" explicit; `log_rank(time, event, group)` (0.11.0). Covariate-adjusted survival (AFT) stays with `polars-statistics-regression` |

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

**No mis-routes detected** — all 78 test prompts resolve to the correct skill based on the
current `description` fields. The 0.10.0 surface was routed by extending the hypothesis-tests, anova and regression
descriptions (one-sample t-test, distribution, autocorrelation and forecast-comparison tests;
pairwise CIs and `p_adjust` `n`; prediction SEs, robust covariance, model comparison,
heteroskedasticity, separation and LOO diagnostics).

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
