# Output Structures

All return types from polars-statistics functions.

## Linear Model Output

Returned by `ols`, `ridge`, `elastic_net`, `wls`, `rls`, `bls`, `nnls`.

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

---

## Quantile Regression Output

Returned by `quantile`.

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

---

## Isotonic Regression Output

Returned by `isotonic`.

```
Struct {
    r_squared: Float64,
    increasing: Boolean,
    fitted_values: List[Float64],
    n_observations: UInt32,
}
```

---

## Condition Number Output

Returned by `condition_number`.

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

---

## Separation Check Output

Returned by `check_binary_separation` and `check_count_sparsity`.

```
Struct {
    has_separation: Boolean,
    separated_predictors: List[UInt32],
    separation_types: List[String],  # "Complete", "Quasi", "MonotonicResponse"
    warning: String,
}
```

---

## VIF Output

Returned by `vif`.

```
Struct {
    terms: List[String],          # "x1", "x2", ...
    vif: List[Float64],
    n_observations: UInt32,
}
```

---

## VIF Mask Output

Returned by `high_vif_predictors`.

```
Struct {
    is_high: List[Boolean],       # one per input feature column
    n_high: UInt32,
    n_features: UInt32,
}
```

---

## GVIF Output

Returned by `generalized_vif`.

```
Struct {
    gvif: List[Float64],          # one value per group
    n_groups: UInt32,
    df: List[UInt32],             # 0.11.0: columns per group (car::vif Df)
    adjusted_gvif: List[Float64], # 0.11.0: GVIF^(1/(2·df))
}
```

---

## Leverage Output

Returned by `leverage`.

```
Struct {
    leverage: List[Float64],      # one h_ii per input row
    n_observations: UInt32,
}
```

---

## Cook's Distance Output

Returned by `cooks_distance`.

```
Struct {
    cooks_d: List[Float64],       # one D_i per input row
    n_observations: UInt32,
}
```

---

## DFFITS Output

Returned by `dffits`.

```
Struct {
    dffits: List[Float64],        # one value per input row
    n_observations: UInt32,
}
```

---

## Influence Mask Output

Returned by `influential_cooks`, `influential_dffits`, `high_leverage_points`.

```
Struct {
    is_influential: List[Boolean],
    n_influential: UInt32,
    n_observations: UInt32,
}
```

---

## Residual Diagnostics Output

Returned by `standardized_residuals`, `studentized_residuals`, `externally_studentized_residuals`, and all GLM residual functions (`logistic_*_residuals`, `poisson_*_residuals`).

```
Struct {
    residuals: List[Float64],     # one residual per input row
    n_observations: UInt32,
}
```

---

## Outlier Mask Output

Returned by `residual_outliers`.

```
Struct {
    is_outlier: List[Boolean],
    n_outliers: UInt32,
    n_observations: UInt32,
}
```

---

## Chi-Squared Output

Returned by `pearson_chi_squared_logistic` and `pearson_chi_squared_poisson`.

```
Struct {
    chi_squared: Float64,
    df_resid: UInt32,
    n_observations: UInt32,
}
```

---

## GLM Output

Returned by `logistic`, `poisson`, `negative_binomial`, `tweedie`, `probit`, `cloglog`.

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

---

## Penalized GLM Output

Returned by `penalized_glm`. See [Penalized GLM](regression/penalized-glm.md).

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    deviance: Float64,
    null_deviance: Float64,
    pseudo_r_squared: Float64,
    log_likelihood: Float64,
    aic: Float64,
    bic: Float64,
    dispersion: Float64,       # 1.0 (Poisson unless estimate_dispersion=True; Binomial; Logistic),
                                # Pearson estimate (Gamma, Tweedie, quasipoisson), or theta (Negative Binomial)
    theta: Float64,            # NaN unless family="negative_binomial"
    accuracy: Float64,         # NaN unless family="logistic"
    has_separation: Boolean,   # family="binomial"/"logistic" only; False otherwise
    iterations: UInt32,
    converged: Boolean,
    n_observations: UInt32,
}
```

---

## AFT Output

Returned by `aft`. See [Survival Regression (AFT)](regression/survival.md). `aft_predict_survival_curve` / `aft_predict_quantiles` return one `List[Float64]` per row.

```
Struct {
    intercept: Float64,
    coefficients: List[Float64],
    scale: Float64,                 # sigma; 1.0 (not estimated) for distribution="exponential"
    log_likelihood: Float64,        # on the time scale, as survreg reports it
    null_log_likelihood: Float64,   # intercept(+scale)-only model
    aic: Float64,
    bic: Float64,
    iterations: UInt32,
    converged: Boolean,
    n_observations: UInt32,
    n_events: UInt32,
    n_censored: UInt32,
}
```

---

## Cox PH Output

Returned by `coxph`. See [Cox proportional hazards](regression/survival.md#cox-proportional-hazards).

```
Struct {
    coefficients: List[Float64],       # log hazard ratios
    std_errors: List[Float64],         # model-based (inverse information)
    z_values: List[Float64],           # robust when `cluster` is given
    p_values: List[Float64],
    hazard_ratios: List[Float64],
    robust_std_errors: List[Float64],  # empty unless `cluster` is given
    log_likelihood: Float64,           # log partial likelihood (unpenalised)
    null_log_likelihood: Float64,      # at beta = 0
    lr_test: Float64,
    lr_p_value: Float64,
    wald_test: Float64,
    wald_p_value: Float64,
    score_test: Float64,
    score_p_value: Float64,
    concordance: Float64,              # Harrell's C
    dxy: Float64,                      # Somers' Dxy = 2 (C - 1/2)
    r_squared: Float64,                # rms::cph R²
    df: UInt32,
    n_observations: UInt32,
    n_events: UInt32,
    iterations: UInt32,
    converged: Boolean,
}
```

`coxph_summary` uses the [Inference Summary Output](#inference-summary-output) (one row per
covariate) and `coxph_predict` the prefix-based prediction struct.

## Cox ZPH Output

Returned by `cox_zph`.

```
Struct {
    term: List[String],        # x1..xp
    chisq: List[Float64],
    df: List[UInt32],
    p_value: List[Float64],
    global_chisq: Float64,
    global_df: UInt32,
    global_p_value: Float64,
}
```

---

## Ordinal Output

Returned by `ordinal`. See [Ordinal & Multi-class Regression](regression/ordinal.md#ordinal).
Intercepts follow `rms::orm` (`P(Y >= y_{j+1}) = F(alpha_j + x'beta)`); `thresholds` are
`MASS::polr`'s `zeta = -alpha`.

```
Struct {
    labels: List[String],                 # one per level
    levels: List[Float64],                # values (codes 0..k-1 for String / Enum)
    counts: List[Float64],                # total weight per level
    intercepts: List[Float64],            # k - 1, decreasing
    thresholds: List[Float64],            # -intercepts (MASS::polr zeta)
    intercept_std_errors: List[Float64],
    coefficients: List[Float64],
    std_errors: List[Float64],            # robust when `cluster` is given
    z_values: List[Float64],
    p_values: List[Float64],
    robust_std_errors: List[Float64],     # (intercepts, slopes); empty unless `cluster`
    log_likelihood: Float64,
    null_log_likelihood: Float64,
    lr_chisq: Float64,
    lr_df: Float64,                       # effective d.f. of the slopes
    lr_p_value: Float64,
    aic: Float64,
    n_observations: UInt32,
    iterations: UInt32,
    converged: Boolean,
}
```

`ordinal_summary` and `continuation_ratio_summary` use the
[Inference Summary Output](#inference-summary-output); `ordinal_predict` the prefix-based
prediction struct.

## Ordinal PO Test Output

Returned by `ordinal_po_test`.

```
Struct {
    statistic: Float64,
    df: UInt32,          # len(columns) * (k - 2)
    p_value: Float64,
}
```

## Class Prediction Output

Returned (per row) by `ordinal_predict_proba`, `continuation_ratio_predict` and
`multinomial_logistic_predict`.

```
Struct {
    {name}_class: String,                  # label of the most probable level / class
    {name}_probabilities: List[Float64],   # in level / class order
}
```

## Continuation-Ratio Output

Returned by `continuation_ratio`. See
[Continuation-Ratio Model](regression/ordinal.md#continuation-ratio-model).

```
Struct {
    labels: List[String],
    terms: List[String],          # Intercept, cohort=y>=…, x1..xp, x<j>:cohort=y>=…
    levels: List[Float64],
    coefficients: List[Float64],
    std_errors: List[Float64],
    z_values: List[Float64],
    p_values: List[Float64],
    log_likelihood: Float64,
    aic: Float64,
    n_observations: UInt32,
    iterations: UInt32,
    converged: Boolean,
}
```

## Multinomial Logistic Output

Returned by `multinomial_logistic`.

```
Struct {
    classes: List[String],               # labels
    class_values: List[Float64],         # values (codes for String / Enum)
    coefficients: List[List[Float64]],   # one row per linear predictor (1 for two classes)
    intercepts: List[Float64],
    log_likelihood: Float64,
    objective: Float64,                  # -log_likelihood + penalty
    accuracy: Float64,                   # training accuracy
    n_observations: UInt32,
    iterations: UInt32,
    converged: Boolean,
}
```

## GLS Output

Returned by `gls`. See [Generalized Least Squares](regression/gls.md#gls).

```
Struct {
    coefficients: List[Float64],               # intercept first
    std_errors: List[Float64],
    t_values: List[Float64],
    p_values: List[Float64],                   # N - p d.f.
    conf_interval_lower: List[Float64],
    conf_interval_upper: List[Float64],
    correlation_params: List[Float64],
    correlation_params_lower: List[Float64],   # intervals(fit, which = "var-cov")
    correlation_params_upper: List[Float64],
    variance_params: List[Float64],
    variance_params_lower: List[Float64],
    variance_params_upper: List[Float64],
    sigma: Float64,
    sigma_lower: Float64,
    sigma_upper: Float64,
    log_likelihood: Float64,                   # REML or ML
    aic: Float64,
    bic: Float64,
    df_residual: Float64,
    n_params: UInt32,
    n_observations: UInt32,
    n_groups: UInt32,
    iterations: UInt32,
    converged: Boolean,
}
```

`gls_summary` uses the [Inference Summary Output](#inference-summary-output) and
`gls_predict` the prefix-based prediction struct.

## Mediation Output

Returned by `mediate`. See [Causal Mediation Analysis](regression/mediation.md).

```
Struct {
    # for each effect in acme, ade, total, prop_mediated:
    {effect}: Float64,               # estimate
    {effect}_std_error: Float64,
    {effect}_statistic: Float64,     # Sobel only; NaN for the resampling methods
    {effect}_p_value: Float64,
    {effect}_ci_lower: Float64,
    {effect}_ci_upper: Float64,
    a: Float64,                      # X in the mediator model
    b: Float64,                      # M in the outcome model
    c_prime: Float64,                # X in the outcome model
    r_squared_mediator: Float64,
    r_squared_outcome: Float64,
    n_observations: UInt32,
    n_sims: UInt32,                  # 0 for Sobel
}
```

`mediate_summary` uses the [Inference Summary Output](#inference-summary-output), one row per
effect.

---

## ALM Output

Returned by `alm`.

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

---

## LmDynamic Output

Returned by `lm_dynamic`.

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

---

## AID Output

Returned by `aid`.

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

---

## AID Anomalies Output

Returned by `aid_anomalies`. Per-row struct (use with `.over()` and `.unnest()`).

```
Struct {
    stockout: Boolean,
    new_product: Boolean,
    obsolete_product: Boolean,
    high_outlier: Boolean,
    low_outlier: Boolean,
}
```

---

## Summary Output

Returned by `*_summary` functions.

```
List[Struct {
    term: String,
    estimate: Float64,
    std_error: Float64,
    statistic: Float64,
    p_value: Float64,
}]
```

---

## Inference Summary Output

Returned by `penalized_glm_summary` and `aft_summary`. See
[Penalized GLM](regression/penalized-glm.md#penalized_glm_summary) and
[Survival Regression (AFT)](regression/survival.md#aft_summary).

```
List[Struct {
    term: String,
    estimate: Float64,
    std_error: Float64,
    statistic: Float64,   # Wald z, normal reference
    p_value: Float64,
    ci_lower: Float64,
    ci_upper: Float64,
}]
```

A widened, 7-field variant of [Summary Output](#summary-output) (adds `ci_lower`/`ci_upper`) —
additive, not a replacement; the shared `summary_output_dtype` and every other `*_summary`
expression are unchanged. Rows are `intercept` (when an intercept is fitted), `x1..xp`, and for
`aft_summary` a trailing `log_scale` row (omitted for `distribution="exponential"`). The
`intercept` row is read directly from the upstream engine's own intercept inference fields,
never recomputed locally.

---

## Prediction Output

Returned by `*_predict` functions.

```
Struct {
    prediction: Float64,
    lower: Float64,
    upper: Float64,
    se: Float64,       # only with se=True (ols/wls/logistic/poisson/tweedie/probit/cloglog)
}
```

Field names carry the `{name}_` prefix (default: the model name). `se` is the standard
error of the predicted mean (R `se.fit`, response scale for GLMs).

---

## Statistical Test Output

Returned by most statistical tests (for example `durbin_watson_test`, see [Time-Series Diagnostics](tests/timeseries.md#durbin_watson_test)).

```
Struct {
    statistic: Float64,
    p_value: Float64,
}
```

Some tests include additional fields like `df`, `n`, `estimate`, `ci_lower`, `ci_upper`
(since 0.11.0: `kruskal_wallis` adds `df`; `brunner_munzel` adds `df`, `estimate`, `ci_lower`,
`ci_upper`; `dagostino` adds `z_skewness`, `z_kurtosis`; `clark_west` adds `p_value_two_sided`).

---

## One-Sample t-Test Output

Returned by `ttest_1samp`. See [Parametric Tests](tests/parametric.md#ttest_1samp).

```
Struct {
    statistic: Float64,
    df: Float64,
    p_value: Float64,
    estimate: Float64,   # sample mean
    ci_lower: Float64,   # -inf for alternative="less"
    ci_upper: Float64,   # +inf for alternative="greater"
    cohens_d: Float64,   # (mean(x) - mu) / sd(x)
}
```

Fewer than 2 finite observations give an all-NaN struct.

---

## Two-Sample t-Test Output

Returned by `ttest_ind` and `ttest_paired` (fields after `p_value` added in 0.11.0). See
[Parametric Tests](tests/parametric.md#ttest_ind).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    df: Float64,         # Welch-Satterthwaite df when equal_var=False
    mean_x: Float64,     # paired: the mean difference
    mean_y: Float64,     # paired: NaN
    ci_lower: Float64,   # CI of the difference, as R t.test
    ci_upper: Float64,
}
```

`yuen_test` returns `statistic`, `p_value`, `df`, `diff`, `trimmed_mean_x`,
`trimmed_mean_y`, `ci_lower`, `ci_upper` (0.11.0, `WRS2::yuen`); `brown_forsythe` returns
`statistic`, `p_value`, `df1`, `df2` (0.11.0).

---

## ANOVA Output

`one_way_anova`, `two_way_anova` and `repeated_measures_anova` return flat structs; the
full field lists (including the 0.11.0 group / cell / marginal means, total and subjects
rows, Mauchly chi-square and corrected degrees of freedom) are on
[Parametric Tests](tests/parametric.md#one_way_anova). List fields (`group_means`,
`cell_means`, `condition_means`, …) follow argument order (one-way) or sorted-label order.

---

## Two-Sample Distribution Test Output

Returned by `ks_test_2sample` and `cvm_test_2sample`. See
[Non-Parametric Tests](tests/nonparametric.md#two-sample-and-k-sample-distribution-tests).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    exact: Boolean,      # whether the exact (vs asymptotic) p-value was computed
}
```

Invalid input (an empty sample) gives NaN statistic / p-value and a null `exact`.

---

## Anderson-Darling k-Sample Output

Returned by `ad_test_ksamp`.

```
Struct {
    ad: Float64,         # kSamples' AD criterion
    statistic: Float64,  # standardized T.AD = (AD - (k - 1)) / sigma_N
    p_value: Float64,    # kSamples' asymptotic p-value
}
```

---

## Epps-Singleton Output

Returned by `epps_singleton_test`.

```
Struct {
    statistic: Float64,
    p_value: Float64,
    df: UInt32,          # rank of the covariance matrix, <= 2 * len(t); null on error
}
```

---

## ACF Output

Returned by `acf` and `pacf`. See [Time-Series Diagnostics](tests/timeseries.md).

```
Struct {
    lags: List[UInt32],      # 0..=max_lag (acf) or 1..=max_lag (pacf)
    values: List[Float64],   # (partial) autocorrelation per lag
    conf_bound: Float64,     # qnorm(0.975) / sqrt(n)
    n: UInt32,               # series length; null on error
}
```

Invalid input (fewer than 2 observations, `max_lag >= n`) gives empty lists. Use
`.explode("lags", "values")` after unnesting for one row per lag.

---

## Portmanteau Test Output

Returned by `ljung_box` and `box_pierce`.

```
Struct {
    statistic: Float64,
    df: Float64,         # lag - fitdf
    p_value: Float64,
}
```

---

## Kaplan-Meier Output

Returned by `kaplan_meier`. See [Survival Analysis](tests/survival.md).

```
Struct {
    time: List[Float64],         # distinct observed times, increasing
    n_risk: List[UInt32],        # number at risk just before each time
    n_event: List[UInt32],       # events at each time
    n_censor: List[UInt32],      # censorings at each time
    survival: List[Float64],     # Kaplan-Meier S(t)
    std_err: List[Float64],      # Greenwood SE of S(t); NaN once S(t) = 0
    ci_lower: List[Float64],     # pointwise bound (NaN where R gives NA)
    ci_upper: List[Float64],
    n: UInt32,                   # observations used; null when there are none
    std_err_log: List[Float64],  # SE of log S(t) (R fit$std.err); inf once S(t) = 0
}
```

The list fields are parallel (one entry per distinct time). No usable rows give empty lists.

---

## Model Evaluation Outputs

Returned by the functions on [Model Evaluation](tests/evaluation.md). Scalars
(`brier_score`, `log_loss`, `ndcg_at_k`, `gini_md`, `effective_sample_size`,
`auc_null_quantile`, `auc_null_p_value`, `nagelkerke_r2`) are plain Float64.

```
# auc
Struct { auc: Float64, dxy: Float64, n_pos: UInt32, n_neg: UInt32, p_value: Float64 }

# roc_curve / pr_curve (parallel lists, one entry per curve point)
Struct { thresholds: List[Float64], fpr: List[Float64], tpr: List[Float64] }
Struct { thresholds: List[Float64], precision: List[Float64], recall: List[Float64] }

# calibration_curve (one entry per non-empty bin)
Struct { bin: List[UInt32], mean_pred: List[Float64], frac_pos: List[Float64],
         n: List[UInt32], ci_lower: List[Float64], ci_upper: List[Float64] }

# confusion_matrix
Struct { labels: List[String], counts: List[List[UInt64]] }

# classification_metrics
Struct { n: UInt32, accuracy, precision, recall, f1, specificity,
         balanced_accuracy, mcc, cohen_kappa: Float64 }

# regression_metrics
Struct { n: UInt32, mae, mse, rmse, mape, smape, median_ae, r2,
         explained_variance, max_error: Float64 }

# ranking_metrics
Struct { n_queries: UInt32, ndcg, map, mrr, precision, recall, hit_rate: Float64 }

# concordance
Struct { c, dxy, gamma, tau_a, concordant, discordant, tied_x, tied_y, tied_xy: Float64,
         n: UInt32 }

# rcorr_cens
Struct { c, dxy, sd: Float64, n, missing, uncensored: UInt32,
         relevant_pairs, concordant, uncertain: Float64 }

# lrm_stats
Struct { obs: UInt32, sum_weights, model_lr, df, p_value, c, dxy, gamma, tau_a, r2,
         r2_n, r2_adj, r2_ess, r2_adj_ess, effective_sample_size, brier, g, gr, gp: Float64 }

# val_prob
Struct { dxy, c, r2, d, d_chisq, d_p, u, u_chisq, u_p, q, brier, intercept, slope,
         emax, e90, eavg, s_z, s_p: Float64, n: UInt32 }

# r2_measures (elementwise)
Struct { r2, r2_adj, r2_ess, r2_adj_ess: Float64 }   # r2_ess / r2_adj_ess null without ess
```

---

## Drift Outputs

Returned by the functions on [Data Drift](tests/drift.md).

```
# psi / kl_divergence / jensen_shannon / hellinger
Struct { statistic: Float64, divergence: Float64, n_bins: UInt32, n_reference: UInt32,
         n_current: UInt32 }
# divergence: the Jensen-Shannon divergence (jensen_shannon only, NaN otherwise);
# n_reference / n_current are null with proportions=True

# binned_proportions (parallel lists, one entry per bin)
Struct { labels: List[String], reference: List[Float64], current: List[Float64] }
# labels: the categories, empty for histogram bins

# tvd_test
Struct { statistic, p_value: Float64, n_categories, n_permutations, n_reference,
         n_current: UInt32 }

# drift_z_test
Struct { statistic, p_value, estimate_reference, estimate_current: Float64,
         n_categories, n_reference, n_current: UInt32 }

# chisq_drift / g_drift (parallel lists, one entry per category)
Struct { statistic, df, p_value: Float64, categories: List[String],
         expected: List[Float64], residuals: List[Float64] }

# column_drift
Struct { test: String, score: Float64, threshold: Float64, drifted: Boolean }

# dataset_drift
Struct { n_columns: UInt32, n_drifted: UInt32, share_drifted: Float64,
         dataset_drift: Boolean }

# energy_distance_1d / empirical_mmd_bandwidth
Struct { distance: Float64 }
Struct { bandwidth: Float64 }
```

`drift_report` returns a DataFrame with columns `column`, `test`, `score`, `threshold`
and `drifted`. Invalid data gives NaN statistics, empty lists and a null `drifted`.

---

## Monitoring Outputs

Returned by the functions on [Model Monitoring](tests/monitoring.md).

```
# calibrate / pca_reconstruction_error / reconstruction_row_errors: Float64 per row
# pca_transform / pca_reconstruct: List[Float64] per row

# reconstruction_error (one chunk)
Struct { n: UInt32, value, std, sampling_error, lower_confidence,
         upper_confidence: Float64 }

# threshold_band
Struct { lower: Float64, upper: Float64 }   # null: no bound on that side

# threshold_alert: Boolean "alert"

# cbpe_estimate (one chunk; flat, 41 fields)
Struct { n: UInt32,
         <metric>_value, <metric>_sampling_error, <metric>_lower_confidence,
         <metric>_upper_confidence: Float64  for each <metric> in
         roc_auc, f1, precision, recall, specificity, accuracy,
         true_positive, false_positive, false_negative, true_negative }

# realized_performance (one chunk)
Struct { n: UInt32, roc_auc, f1, precision, recall, specificity, accuracy,
         true_positive, false_positive, false_negative, true_negative: Float64 }

# embedding_distance_drift / embedding_ratio_drift / embedding_mmd_drift
Struct { method: String, score: Float64, threshold: Float64, drifted: Boolean }

# embedding_mmd_bandwidth
Struct { bandwidth: Float64 }
```

An empty chunk gives NaN and a null `n`; invalid embedding data gives a NaN score and a
null `drifted`.

---

## Log-Rank Output

Returned by `log_rank`. See [Survival Analysis](tests/survival.md#log_rank).

```
Struct {
    statistic: Float64,          # chi-squared
    df: Float64,                 # groups with expected > 0, minus one
    p_value: Float64,
    groups: List[String],        # sorted labels
    n: List[UInt32],             # observations per group
    observed: List[Float64],     # events per group
    expected: List[Float64],     # expected events per group under H0
}
```

Fewer than 2 groups give NaN statistics and empty lists.

---

## SPA Output

Returned by `spa_test` and `mspe_adjusted`. See [Forecast Comparison](tests/forecast.md#spa_test).

```
Struct {
    statistic: Float64,
    p_value_consistent: Float64,   # Hansen's SPA_c
    p_value_upper: Float64,        # SPA_u (White's Reality Check)
    best_model_idx: UInt32,
    p_value_lower: Float64,        # SPA_l, appended in 0.10.0
}
```

---

## MCS Output

Returned by `model_confidence_set`. See
[Forecast Comparison](tests/forecast.md#model_confidence_set).

```
Struct {
    included_models: List[UInt32],    # ascending model indices in the MCS
    mcs_p_value: Float64,             # MCS p-value at which elimination stopped
    mcs_p_values: List[Float64],      # per model (by position), appended in 0.10.0
    elimination_order: List[UInt32],  # worst first, best last, appended in 0.10.0
    eliminated_models: List[UInt32],  # removed models in elimination order, 0.11.0
    step_p_values: List[Float64],     # raw p-value per tested step (by step), 0.11.0
}
```

---

## MMD Output

Returned by `mmd_test` and `mmd_test_nd` (0.11.0). See
[Forecast Comparison](tests/forecast.md#mmd_test).

```
Struct {
    statistic: Float64,  # unbiased MMD^2
    p_value: Float64,
    bandwidth: Float64,  # kernel bandwidth used (NaN: linear/polynomial), appended in 0.10.0
}
```

---

## Wasserstein Output

Returned by `wasserstein_distance` and `wasserstein_test` (both new in 0.11.0). See
[Forecast Comparison](tests/forecast.md#wasserstein_distance).

```
# wasserstein_distance
Struct {
    distance: Float64,         # p-Wasserstein distance
}

# wasserstein_test
Struct {
    distance: Float64,
    distance_normed: Float64,  # distance / max(population sd of x, 0.001)
    p_value: Float64,          # permutation p-value (NaN when n_permutations=0)
}
```

---

## Pairwise Comparison Output

Returned by `tukey_hsd`, `pairwise_t_test`, `dunn_test`. See
[Post-hoc Tests & Multiple Comparisons](tests/posthoc.md).

```
List[Struct {
    group1: String,
    group2: String,
    n1: UInt32,
    n2: UInt32,
    estimate: Float64,     # mean/mean-rank difference, group2 - group1
    statistic: Float64,
    df: Float64,           # per-pair Welch df for pairwise_t_test(pooled_sd=False); NaN for dunn_test
    p_value: Float64,
    p_adj: Float64,        # == p_value for tukey_hsd (already simultaneous)
    ci_lower: Float64,     # NaN for dunn_test; -inf for one-sided "less" pairwise_t_test
    ci_upper: Float64,     # NaN for dunn_test; +inf for one-sided "greater" pairwise_t_test
}]
```

One row per call (`returns_scalar=True`); explode to one row per pairwise comparison with
`.explode("col").struct.unnest()`. For `k` groups there are `k(k-1)/2` rows. Rows with a
null/NaN value or a null group are dropped before computing; fewer than 2 usable groups give
an empty list, never an exception.

---

## Elementwise Float64 Output

Returned by `p_adjust`, `ptukey`, `qtukey`. See
[Post-hoc Tests & Multiple Comparisons](tests/posthoc.md).

A bare `Float64` expression — no `Struct` wrapper — the same length as the input column(s).
`p_adjust` is a whole-column operation (adjusts the full family together, not value-by-value);
`ptukey`/`qtukey` are genuinely elementwise and broadcast scalar arguments against column
arguments. All three return `NaN` (never an exception) for invalid input rather than raising.

---

## Heteroskedasticity Test Output

Returned by `ps.breusch_pagan` and `ps.white_test`.

```
Struct {
    statistic: Float64,   # χ² score statistic (Koenker n·R², or BP 1979 ESS/2)
    df: Float64,          # rank of the auxiliary regressors
    p_value: Float64,     # upper-tail χ²(df) p-value
}
```

---

## Exact Separation Output

Returned by `ps.detect_separation`.

```
Struct {
    separated: Boolean,          # null when there are no complete rows
    infinite: List[Float64],     # ±inf for diverging coefficients, 0 otherwise (intercept first)
    direction: List[Float64],    # separating direction, |β_j| ≤ 1
}
```

---

## Nested F Test Output

Returned by `ps.nested_f_test` (R `anova(lm(reduced), lm(full))`).

```
Struct {
    f_statistic: Float64,
    df1: UInt32,                   # rank the full model adds
    df2: UInt32,                   # residual df of the full model
    p_value: Float64,
    rss_reduced: Float64,
    rss_full: Float64,
    adj_r_squared_reduced: Float64,
    adj_r_squared_full: Float64,
    n_observations: UInt32,
}
```

NaN / null fields when the models are not nested or a fit fails.

---

## ANOVA Table Output

Returned by `ps.anova_table` (R `anova(lm)` / `car::Anova(type = 2)`).

```
Struct {
    term: List[String],          # one entry per term
    df: List[UInt32],            # rank the term adds (0: aliased)
    sum_sq: List[Float64],
    mean_sq: List[Float64],
    f_statistic: List[Float64],  # NaN when df = 0
    p_value: List[Float64],
    residual_df: UInt32,
    residual_sum_sq: Float64,
    residual_mean_sq: Float64,
    n_observations: UInt32,
}
```

---

## GLM Likelihood Inference Output

Added in 0.11.0. See [Model Comparison & Heteroskedasticity](regression/inference.md#lr_test).

```
# ps.lr_test (anova(test = "LRT"))
Struct {
    statistic: Float64,        # (D_reduced - D_full) / dispersion
    df: UInt32,
    p_value: Float64,
    deviance_reduced: Float64,
    deviance_full: Float64,
    dispersion: Float64,       # 1 for binomial / Poisson / negative binomial
    n_observations: UInt32,
}

# ps.glm_score_test (anova(test = "Rao"), statmod::glm.scoretest)
Struct {
    statistic: Float64,
    df: UInt32,
    p_value: Float64,
    z: List[Float64],          # one per added column
    n_observations: UInt32,
}

# ps.profile_confint (confint(glm))
Struct {
    estimate: List[Float64],   # intercept first
    lower: List[Float64],      # NaN when the profile grid does not reach the bound
    upper: List[Float64],
    n_observations: UInt32,
}
```

`ps.wald_test(...)` is a plain function returning a `dict` with `statistic`, `df`,
`p_value`, `f_statistic` and `df_residual`.

---

## Variance Decomposition Output

Returned by `ps.variance_decomposition` (0.11.0, R `olsrr::ols_eigen_cindex`). See
[Diagnostics](regression/diagnostics.md#variance_decomposition).

```
Struct {
    eigenvalue: List[Float64],
    condition_index: List[Float64],
    proportions: List[List[Float64]],   # one inner list per eigenvalue
    n_observations: UInt32,
}
```

---

## Quantile Process Output

Returned by `ps.quantile_process` (0.11.0). One row per `(tau, term)`. See
[Summary & Prediction](regression/summary-predict.md).

```
List[Struct {
    tau: Float64,
    term: String,
    estimate: Float64,
    std_error: Float64,    # NaN unless se= is given
    statistic: Float64,
    p_value: Float64,
    conf_low: Float64,     # at level=
    conf_high: Float64,
}]
```

`ps.quantile_summary(se=...)` (0.11.0) fills `std_error`, `statistic` and `p_value` of the
[Summary Output](#summary-output); they are NaN by default.

---

## Augment Output

Returned by `ps.augment` and every `.augment(x, y, ...)` PyModel method (`OLS`, `WLS`,
`Poisson`, `Logistic`, `Probit`, `Cloglog`, `LogisticRegression`, `NegativeBinomial`,
`Tweedie`, `Gamma`). See [Diagnostics](regression/diagnostics.md#augment-per-observation-diagnostics).

```
Struct {
    fitted: Float64,          # fitted value (response scale)
    residual: Float64,        # residual of residual_type
    std_residual: Float64,    # standardized residual (R's rstandard)
    stud_residual: Float64,   # externally studentized residual (R's rstudent)
    leverage: Float64,        # hat-matrix diagonal (R's hatvalues)
    cooks_d: Float64,         # Cook's distance (R's cooks.distance)
    dffits: Float64,          # scaled change in fitted value when the row is dropped
    loo_residual: Float64,    # (y - ŷ)/(1 - h), PRESS residual (ols/wls; NaN for GLMs)
    loo_fitted: Float64,      # leave-one-out prediction ŷ₍ᵢ₎ (ols/wls; NaN for GLMs)
    approx_loo_fitted: Float64,    # one-step approximate LOO mean (GLMs; NaN for ols/wls)
    approx_loo_residual: Float64,  # y - approx_loo_fitted (GLMs; NaN for ols/wls)
}
```

The four leave-one-out fields were appended in the anofox-regression 0.12 update; the
first seven fields and their order are unchanged.

One row per input row (`returns_scalar=False`, like the `*_predict` expressions). Rows with a
non-finite `y`/`x` (or, for `wls`/`model="wls"`, a non-finite/negative weight) come back all
`NaN`; the surviving rows equal a fit without that row. The PyModel `.augment()` dict uses the
same keys plus a trailing `resid_type` (the resolved `residual_type` string).

---

## EB Shrinkage Output

Returned by `ps.eb_shrink`. See [Empirical-Bayes Shrinkage](regression/shrinkage.md).

```
Struct {
    shrunken: Float64,       # empirical-Bayes shrunken estimate (BLUP)
    shrunken_se: Float64,    # SE of the shrunken estimate
    weight: Float64,         # inverse-variance weight used for this row
    mu: Float64,             # pooled mean (repeated on every row)
    mu_se: Float64,          # SE of the pooled mean (repeated on every row)
    tau_squared: Float64,    # between-group variance estimate (repeated on every row)
    i_squared: Float64,      # Higgins-Thompson I^2 (repeated on every row)
    q: Float64,              # Cochran's Q heterogeneity statistic (repeated on every row)
    n_groups: UInt32,        # number of usable rows (repeated on every row)
}
```

One row per input row (`returns_scalar=False`) — every shrunken value belongs to an input row,
so `.over(family)` shrinks per family directly. Rows with a null/non-finite `estimate` or a
non-positive/non-finite `std_error` stay `NaN`-aligned and are excluded from `mu`/`tau_squared`/
`n_groups`; fewer than 2 usable rows give all-`NaN` rows with `n_groups == 0`, never an
exception.

---

## Mann-Whitney / Wilcoxon Output

Returned by `mann_whitney_u` and `wilcoxon_signed_rank`. See
[Non-Parametric Tests](tests/nonparametric.md).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    estimate: Float64,    # Hodges-Lehmann shift (mann_whitney_u) / pseudo-median (wilcoxon_signed_rank)
    ci_lower: Float64,
    ci_upper: Float64,
}
```

`estimate`/`ci_lower`/`ci_upper` are trailing fields added in 0.8.0 — the first two fields
(`statistic`, `p_value`) are unchanged in order and value. They are `NaN` unless `conf_level`
is given (R reports them only with `conf.int = TRUE`); a one-sided `alternative` gives an
infinite bound. Values match R `wilcox.test(conf.int = TRUE)` on 126 upstream reference cases
and equal the [`MannWhitneyU`/`WilcoxonSignedRank`](classes/tests.md) classes' `estimate`/
`conf_int` exactly.

---

## Correlation Output

Returned by `pearson`, `spearman`, `kendall`, `distance_cor`, `partial_cor`, `semi_partial_cor`, `icc`.

```
Struct {
    estimate: Float64,
    statistic: Float64,
    p_value: Float64,
    ci_lower: Float64,
    ci_upper: Float64,
    n: UInt32,
}
```

`distance_cor` appends `dcov`, `dvar_x`, `dvar_y` (Float64, since 0.11.0: the V-statistic distance
covariance and variances, as R `energy::dcov`). Its `ci_lower`/`ci_upper` are always `NaN`, and
with `n_permutations=0` its `p_value` is a `1.0` placeholder, not a test result — see
[`distance_cor`](tests/correlation.md#distance_cor).

---

## TOST Equivalence Output

Returned by all `tost_*` functions.

```
Struct {
    estimate: Float64,
    ci_lower: Float64,
    ci_upper: Float64,
    bound_lower: Float64,
    bound_upper: Float64,
    tost_p_value: Float64,
    equivalent: Boolean,
    alpha: Float64,
    n: UInt32,
    lower_statistic: Float64,   # test of H0: effect <= bound_lower (0.11.0)
    lower_p_value: Float64,
    upper_statistic: Float64,   # test of H0: effect >= bound_upper (0.11.0)
    upper_p_value: Float64,
    df: Float64,                # NaN for proportion, Wilcoxon and bootstrap TOST (0.11.0)
}
```

See [TOST Return Structure](tests/tost.md#return-structure) for the statistic and `df` of each test.

---

## Effect Size Output

Returned by `cohens_d`, `cohens_d_one_sample`, `rank_biserial`,
`matched_pairs_rank_biserial`, `rank_biserial_from_u`. See
[Effect Sizes & Bootstrap CIs](tests/effect-sizes.md).

```
Struct {
    estimate: Float64,
}
```

---

## Jarque-Bera Output

Returned by `jarque_bera`. See [Distributional Tests](tests/distributional.md).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    skewness: Float64,
    kurtosis: Float64,
    n: UInt32,
}
```

Fewer than 3 finite values, a non-finite input, or constant data yield NaN
`statistic`/`p_value`/`skewness`/`kurtosis` and `n == 0` (never an exception).

---

## Bootstrap CI Output

Returned by `bootstrap_mean_ci` and `bootstrap_ci` (any `method`). See
[Effect Sizes & Bootstrap CIs](tests/effect-sizes.md).

```
Struct {
    estimate: Float64,
    se: Float64,
    ci_lower: Float64,
    ci_upper: Float64,
    conf_level: Float64,
    n_bootstrap: UInt32,
}
```

`se` is the bootstrap standard error (the sample SD of the resampled replicates).
Invalid parameters (`n_bootstrap < 2`, `conf_level` outside `(0, 1)`, fewer than 2
finite observations) yield an all-NaN struct, never an exception.

---

## Fisher Exact Output

Returned by `fisher_exact` and `fisher_exact_conditional`. See
[Categorical Tests](tests/categorical.md).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    ci_lower: Float64,
    ci_upper: Float64,
}
```

`statistic` is the odds ratio: for `fisher_exact` this is the sample odds ratio
(`ad/bc`) with a two-sided Woolf (logit) interval; for `fisher_exact_conditional`
it is R `fisher.test`'s conditional maximum-likelihood odds ratio with the exact
conditional interval. `ci_lower`/`ci_upper` were added to `fisher_exact` in 0.8.0 —
previously the struct had only `statistic`/`p_value`. One-sided `alternative` values
give a one-sided interval (`"greater"` → `ci_upper = +inf`, `"less"` → `ci_lower = 0.0`).

---

## Contingency Chi-Square Output

Returned by `chisq_test`, `chisq_goodness_of_fit`, `g_test` and `mcnemar_test`. See
[Categorical Tests](tests/categorical.md).

```
Struct {
    statistic: Float64,
    p_value: Float64,
    df: Float64,
    n: UInt32,
    expected: List(List(Float64)),   # chisq_test, g_test (0.11.0); one list per table row
    residuals: List(List(Float64)),  # chisq_test only (0.11.0): Pearson (o - e) / sqrt(e)
}
```

`chisq_goodness_of_fit` returns `expected` and `residuals` as `List(Float64)` (one value per
category, 0.11.0). `mcnemar_test` has only the first four fields.

---

## Association Output

Returned by `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef`. See
[Categorical Tests](tests/categorical.md#agreement-and-association-measures).

```
Struct {
    estimate: Float64,   # kappa, V, phi or C
    statistic: Float64,  # z statistic (cohen_kappa); NaN for the other three
    p_value: Float64,    # two-sided normal p-value of z (cohen_kappa); NaN otherwise
    se: Float64,         # 0.11.0; cohen_kappa only, NaN otherwise
    ci_lower: Float64,   # 0.11.0; 95% Wald interval, cohen_kappa only
    ci_upper: Float64,   # 0.11.0
}
```

Changed in 0.11.0: `statistic` used to hold the standard error; it now holds z and the SE
moved to `se`.
