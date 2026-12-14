# Coverage Audit: anofox-statistics 0.10.1 → polars-statistics Python API

**Researched:** 2026-12-14 (polars-statistics `main` @ 5cb82ef, Cargo pin `anofox-statistics = "=0.10.1"`)
**Method:**
- Upstream surface: every `pub fn` / `pub struct` / `pub enum` (and `impl` methods) under
  `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/anofox-statistics-0.10.1/src`, plus the
  re-exports in `lib.rs` and each `mod.rs`. Line numbers below (`file:line`) are relative to that `src/`.
- Exposure: `use anofox_statistics::…` imports in `src/expressions/*.rs` and `src/pymodels/*.rs`,
  the Python builders in `python/polars_statistics/exprs/*.py`, `__init__.py` `__all__`, and the stub.
- Output fields: checked against the **live** extension (`.venv`, polars 1.36.1, `.so` built
  2026-12-14 08:48) by running each builder and printing its output dtype. No build was run.
- Validation context: `~/projects/rust/anofox-statistics-rs` at tag `v0.10.1` (`R/VALIDATION.md`, `R/data/`).

**Classification rule.** EXPOSED = the capability and all its behaviour-changing options are reachable
from Python and the material result fields are returned. PARTIAL = reachable, but an option/variant
or a material result field is missing from at least the Polars expression (the note says whether a
PyO3 class covers it). MISSING = not reachable. Echo-back fields (`method` strings, `alternative`,
`null_value`, `n_x`/`n_y`, `n_bootstrap`, `n_permutations`) are not counted as gaps.

## 1. Summary

| Module | Upstream capabilities | EXPOSED | PARTIAL | MISSING |
|---|---:|---:|---:|---:|
| parametric | 10 | 4 | 6 | 0 |
| nonparametric | 12 | 9 | 2 | 1 |
| distributional | 3 | 2 | 1 | 0 |
| correlation | 7 | 5 | 2 | 0 |
| categorical | 14 | 7 | 7 | 0 |
| modern | 8 | 4 | 1 | 3 |
| forecast | 5 | 3 | 2 | 0 |
| posthoc | 6 | 6 | 0 | 0 |
| resampling | 8 | 3 | 4 | 1 |
| timeseries | 6 | 6 | 0 | 0 |
| equivalence | 12 | 11 | 1 | 0 |
| classification | 10 | 0 | 0 | 10 |
| metrics | 5 | 0 | 0 | 5 |
| survival | 2 | 0 | 0 | 2 |
| multivariate (PCA) | 5 | 0 | 0 | 5 |
| monitoring (CBPE, reconstruction, thresholds) | 12 | 0 | 0 | 12 |
| drift | 35 | 0 | 0 | 35 |
| **Total** | **160** | **60** | **26** | **74** |

The modules that polars-statistics already wraps are nearly complete. The remaining gaps are fields
the expressions leave out, plus a few kernels and functions. Six modules added upstream in
0.8–0.10 are not wrapped at all: drift, classification, metrics, survival, multivariate and
monitoring. They account for 69 of the 74 MISSING items.

## 2. Excluded (internal / not a user capability)

- `error::{StatError, Result}` (error.rs:4,13); `utils::*` (mean, variance, median, trimmed_mean,
  skewness, kurtosis, SmoothSpline, rng, select, finite): helper math.
- `test_result::TestResult` (test_result.rs:58) and ~45 `From<…Result> for TestResult` impls, plus
  `TwoWayAnovaResult::to_test_results` / `RmAnovaResult::to_test_results` (test_result.rs:404,419):
  a unified result-shape refactor. These add no statistics. See the optional family X in §4.
- `forecast::spa_common::{validate_model_data, validate_finite_data, validate_spa_parameters}`
  (spa_common.rs:40,71,84): input validators.
- `CorrelationMethod` (correlation/mod.rs:29), `PAdjustMethod::r_name`, `ICCType: Display`,
  `DriftTest::{name, from_name, is_p_value, supports_categorical}` (drift/column.rs:99–176): labels
  and parsing helpers. Wrappers use them internally.
- `drift::defaults::*` constants (drift/defaults.rs:16–75) and `EmbeddingThreshold::evidently_*`
  presets (defaults.rs:87,97). They become Python defaults inside the drift family; they are not
  capabilities of their own.
- `EquivalenceBounds::{to_raw, validate}`, `TostResult::{is_equivalent, summary}`
  (equivalence/bounds.rs:73,96; equivalence/mod.rs:91,96): already covered by `equivalent`, the
  `bound_*` fields and the `bounds_type` parser.
- Plain variants that a `_with_conf_level` / `_with_options` sibling covers:
  `binom_test`, `prop_test_one`, `prop_test_two`, `fisher_exact`, `pairwise_t_test`,
  `calibration_curve` (counted once with their sibling).

## 3. Per-capability inventory

### 3.1 parametric

| Upstream (file:line) | Status | Python name | Gap |
|---|---|---|---|
| `t_test` + `TTestKind::{Welch,Student,Paired}` (ttest.rs:70,7) | PARTIAL | `ttest_ind`, `ttest_paired`; classes `TTestInd`, `TTestPaired` | Expressions return only `{statistic, p_value}` even though they accept `conf_level`. They drop `df`, `mean_x`, `mean_y` and `conf_int`. The classes expose all of them. |
| `t_test_one_sample` (ttest.rs:106) | EXPOSED | `ttest_1samp` | Full: df, estimate, CI, cohens_d. |
| `one_way_anova` + `AnovaKind::{Fisher,Welch}` (anova.rs:303,23) | PARTIAL | `one_way_anova(kind=)` | Drops `group_sizes`, `group_means`, `grand_mean`, `ss_total`. |
| `two_way_anova` (anova.rs:904) | PARTIAL | `two_way_anova` | Drops `levels_a/b`, the `total` row, `cell_means`, `marginal_means_a/b`. |
| `repeated_measures_anova` (anova.rs:1165) | PARTIAL | `repeated_measures_anova(compute_sphericity=)` | Drops the `subjects` row, Mauchly `chi_square`/`df`, GG/HF `df_num_corrected`/`df_den_corrected`, `condition_means`, `subject_means`. |
| `brown_forsythe` (levene.rs:87) | PARTIAL | `brown_forsythe`, `BrownForsythe` | `df1`, `df2` missing from both the expression and the class. |
| `yuen_test` (yuen.rs:50) | PARTIAL | `yuen_test`, `YuenTest` | The expression returns only `{statistic, p_value}`. It drops `df`, `diff`, the trimmed means and the CI. The class is complete. |
| `cohens_d` (effect_size.rs:44) | EXPOSED | `cohens_d(kind=student/welch/paired, mu=)` | |
| `cohens_d_one_sample` (effect_size.rs:91) | EXPOSED | `cohens_d_one_sample` | |
| `Alternative::{TwoSided,Less,Greater}` (ttest.rs:18) | EXPOSED | `alternative=` on every test whose upstream function takes it | |

### 3.2 nonparametric

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `mann_whitney_u` (wilcoxon.rs:106) | EXPOSED | `mann_whitney_u`, `MannWhitneyU` | All options (correction, exact, conf_level, mu) |
| `wilcoxon_signed_rank` (wilcoxon.rs:250) | EXPOSED | `wilcoxon_signed_rank`, `WilcoxonSignedRank` | |
| `kruskal_wallis` (kruskal.rs:77) | PARTIAL | `kruskal_wallis`, `KruskalWallis` | `df` missing everywhere |
| `brunner_munzel` (brunner_munzel.rs:94) | PARTIAL | `brunner_munzel(alpha=)`, `BrunnerMunzel` | The expression drops `df`, `estimate` and the CI, although it accepts `alpha`. The class is complete. |
| `rank` (ranks.rs:50) | MISSING | — | Average-rank ties. Polars-native `rank("average")` is equivalent. Low priority. |
| `rank_biserial` (wilcoxon.rs:480) | EXPOSED | `rank_biserial` | |
| `matched_pairs_rank_biserial` (wilcoxon.rs:514) | EXPOSED | `matched_pairs_rank_biserial` | |
| `rank_biserial_from_u` (wilcoxon.rs:456) | EXPOSED | `rank_biserial_from_u` | |
| `ks_test_2sample` (ks.rs:63) | EXPOSED | `ks_test_2sample(alternative, exact)` | |
| `cvm_test_2sample` + `CvmMethod` (cramer_von_mises.rs:73,9) | EXPOSED | `cvm_test_2sample(method=auto/exact/asymptotic)` | |
| `ad_test_ksamp` (anderson_darling.rs:63) | EXPOSED | `ad_test_ksamp(midrank=)` | |
| `epps_singleton_test` (epps_singleton.rs:78) | EXPOSED | `epps_singleton_test(t=)` | |

### 3.3 distributional

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `shapiro_wilk` (normality.rs:23) | EXPOSED | `shapiro_wilk`, `ShapiroWilk` | |
| `dagostino_k_squared` (dagostino.rs:44) | PARTIAL | `dagostino`, `DAgostino` | `z_skewness`, `z_kurtosis` missing everywhere |
| `jarque_bera` (jarque_bera.rs:43) | EXPOSED | `jarque_bera` | |

### 3.4 correlation

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `pearson` (pearson.rs:43) | EXPOSED | `pearson(conf_level=)` | |
| `spearman` (spearman.rs:39) | EXPOSED | `spearman(conf_level=)` | |
| `kendall` + `KendallVariant::{TauA,TauB,TauC}` (kendall.rs:57,9) | EXPOSED | `kendall(variant="a"/"b"/"c")` | |
| `distance_cor` (distance.rs:63) | PARTIAL | only via `distance_cor(n_permutations=0)` | That call returns p = 1.0, not null (distance.rs:164). `dcov`, `dvar_x` and `dvar_y` are dropped. |
| `distance_cor_test` (distance.rs:127) | PARTIAL | `distance_cor(n_permutations, seed)` | `dcov`, `dvar_x` and `dvar_y` are dropped. `ci_lower`/`ci_upper` are always NaN placeholders. |
| `partial_cor`, `semi_partial_cor` (partial.rs:60,215) | EXPOSED | `partial_cor`, `semi_partial_cor` | `df` and `n_controls` are not returned, but both follow from the inputs. |
| `icc` + `ICCType` (all 6) (icc.rs:100,11) | EXPOSED | `icc(icc_type=icc1…icc3k)` | |

### 3.5 categorical

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `binom_test_with_conf_level` (proportions.rs:323) | EXPOSED | `binom_test` | Quirk: the `statistic` field repeats `estimate` (categorical.rs:130). |
| `prop_test_one_with_conf_level` (proportions.rs:93) | EXPOSED | `prop_test_one` | |
| `prop_test_two_with_conf_level` (proportions.rs:191) | EXPOSED | `prop_test_two(correction=)` | `estimate` = p1 − p2. The individual proportions follow from the inputs. |
| `chisq_test` (chisq.rs:52) | PARTIAL | `chisq_test(correction=)` | Drops `expected` and `residuals` (matrices). |
| `chisq_goodness_of_fit` (chisq.rs:160) | PARTIAL | `chisq_goodness_of_fit` | Drops `expected` and `residuals`. |
| `g_test` (chisq.rs:284) | PARTIAL | `g_test` | Drops `expected`. |
| `fisher_exact_with_conf_level` (fisher.rs:76) | EXPOSED | `fisher_exact` | The odds ratio is returned in the `statistic` field. |
| `fisher_exact_conditional` (fisher.rs:207) | EXPOSED | `fisher_exact_conditional` | |
| `mcnemar_test` (mcnemar.rs:59) | EXPOSED | `mcnemar_test(correction=)` | |
| `mcnemar_exact` (mcnemar.rs:130) | EXPOSED | `mcnemar_exact` | |
| `cohen_kappa` (association.rs:268) | PARTIAL | `cohen_kappa(weighted=)` | **The SE is returned in the `statistic` field** (categorical.rs:570). `z` and the CI are dropped. |
| `cramers_v` (association.rs:72) | PARTIAL | `cramers_v` | The SE is in `statistic` and `p_value` is always NaN. The CI is dropped. |
| `phi_coefficient` (association.rs:139) | PARTIAL | `phi_coefficient` | Same mapping as `cramers_v`. The CI is dropped. |
| `contingency_coef` (association.rs:193) | PARTIAL | `contingency_coef` | Same mapping as `cramers_v`. The CI is dropped. |

### 3.6 modern

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `energy_distance_test_1d` (energy.rs:326) | EXPOSED | `energy_distance` | |
| `energy_distance_test` (n-d) (energy.rs:286) | EXPOSED | `energy_distance_nd(x_cols, y_cols)` | |
| `mmd_test_1d` (mmd.rs:308) | EXPOSED | `mmd_test(bandwidth="median")` | |
| `mmd_test` + `Kernel` (mmd.rs:161,10) | PARTIAL | `mmd_test(bandwidth=float)` | 1-D Gaussian only (modern.rs:88). Missing: the `Linear`, `Polynomial{degree,scale,offset}` and `Laplacian{bandwidth}` kernels, and a **multivariate** MMD (no `mmd_test_nd`). |
| `median_heuristic_bandwidth_1d` (mmd.rs:344) | EXPOSED | the `bandwidth` field of `mmd_test` | |
| `median_heuristic_bandwidth` (n-d) (mmd.rs:366) | MISSING | — | Needed by an n-d MMD. |
| `wasserstein_distance_1d` (wasserstein.rs:91) | MISSING | — | p-Wasserstein distance (p ≥ 1). |
| `wasserstein_test_1d` (wasserstein.rs:131) | MISSING | — | Returns `distance`, `distance_normed` and a permutation p-value. |

### 3.7 forecast

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `diebold_mariano` + `LossFunction`, `VarEstimator` (diebold_mariano.rs:62,8,17) | EXPOSED | `diebold_mariano(loss, horizon, alternative, varestimator)` | |
| `clark_west` (clark_west.rs:42) | PARTIAL | `clark_west` | `p_value_two_sided` missing |
| `spa_test` (spa.rs:55) | EXPOSED | `spa_test` | all three p-values + best_model_idx |
| `mspe_adjusted_spa` (mspe_adjusted.rs:58) | EXPOSED | `mspe_adjusted` | |
| `model_confidence_set{,_with_method}` + `MCSStatistic` (mcs/mod.rs:34,77) | PARTIAL | `model_confidence_set(statistic, bootstrap_method=iid/stationary/circular/moving_block)` | The per-step `elimination_sequence[].p_value` (the raw step p-value) and `eliminated_models` are missing. `elimination_order` and `mcs_p_values` are present. |

### 3.8 posthoc (complete)

| Upstream | Status | Python name |
|---|---|---|
| `p_adjust`, `p_adjust_n` + `PAdjustMethod` (all 7) (p_adjust.rs:94,119,8) | EXPOSED | `p_adjust(method, n=)` |
| `ptukey`, `qtukey` (tukey_dist.rs:198,256) | EXPOSED | `ptukey`, `qtukey` (nranges, lower_tail) |
| `tukey_hsd` (tukey_hsd.rs:35) | EXPOSED | `tukey_hsd` (list-of-struct) |
| `pairwise_t_test_with_conf_level` (pairwise_t.rs:98) | EXPOSED | `pairwise_t_test(pooled_sd, p_adjust_method, alternative, conf_level)` |
| `dunn_test` (dunn.rs:33) | EXPOSED | `dunn_test` |

### 3.9 resampling

| Upstream | Status | Python name | Gap |
|---|---|---|---|
| `bootstrap_mean_ci{,_with_options}` (bootstrap_ci.rs:309,273) | EXPOSED | `bootstrap_mean_ci(method=, block_length=)` | |
| `bootstrap_ci{,_with_options}` (closure statistic) (bootstrap_ci.rs:116,228) | PARTIAL | `bootstrap_ci(statistic="mean"/"median"/"std")` | An arbitrary statistic is deliberately out of scope (resampling.rs:5–10). |
| `BootstrapMethod::{Iid,Stationary,CircularBlock,MovingBlock}` (bootstrap.rs:210) | EXPOSED | `method=` on bootstrap_*_ci and `bootstrap_method=` on MCS | |
| `StationaryBootstrap` (bootstrap.rs:10) | PARTIAL | `StationaryBootstrap` | `sample_indices` (bootstrap.rs:53) not bound |
| `CircularBlockBootstrap` (bootstrap.rs:88) | PARTIAL | `CircularBlockBootstrap` | `sample_indices` (bootstrap.rs:123) not bound |
| `MovingBlockBootstrap` (bootstrap.rs:160) | PARTIAL | `MovingBlockBootstrap` | `sample_indices` (bootstrap.rs:188) not bound |
| `permutation_t_test` (permutation.rs:179) | EXPOSED | `permutation_t_test` | |
| `PermutationEngine` (generic closure) (permutation.rs:73) | MISSING | — | Takes a Rust closure. Awkward to expose; see §5. |

### 3.10 timeseries (complete)

| Upstream | Status | Python name |
|---|---|---|
| `acf`, `pacf` (autocorrelation.rs:72,87) | EXPOSED | `acf`, `pacf` |
| `ljung_box`, `box_pierce` (portmanteau.rs:67,76) | EXPOSED | `ljung_box`, `box_pierce` (lag, fitdf) |
| `durbin_watson` (autocorrelation.rs:121) | EXPOSED (indirect) | the `statistic` field of `durbin_watson_test` |
| `durbin_watson_test` (dwtest.rs:67) | EXPOSED | `durbin_watson_test(alternative, exact, with_intercept)` |

### 3.11 equivalence

| Upstream | Status | Python name |
|---|---|---|
| `tost_t_test_one_sample/two_sample/paired` (ttest_tost.rs:38,143,279) | EXPOSED | same names (pooled=) |
| `tost_correlation` + `CorrelationTostMethod` (correlation_tost.rs:49,12) | EXPOSED | `tost_correlation(method, rho_null)` |
| `tost_prop_one`, `tost_prop_two` (proportion_tost.rs:37,184) | EXPOSED | same names |
| `tost_wilcoxon_paired`, `tost_wilcoxon_two_sample` (wilcoxon_tost.rs:46,141) | EXPOSED | same names |
| `tost_bootstrap` (bootstrap_tost.rs:42) | EXPOSED | `tost_bootstrap` |
| `tost_yuen` (yuen_tost.rs:41) | EXPOSED | `tost_yuen(trim=)` |
| `EquivalenceBounds::{Raw,Symmetric,CohenD}` (bounds.rs:10) | EXPOSED | `bounds_type="raw"/"symmetric"/"cohen_d"` |
| `TostResult` detail (equivalence/mod.rs:64) | PARTIAL | `lower_test` and `upper_test` (`OneSidedTestResult`: statistic, p_value, rejected) and `df` are dropped from all 10 TOST outputs. |

### 3.12 classification (all MISSING)

| Upstream | Signature essentials |
|---|---|
| `auc` (classification/metrics.rs:14) | scores, labels: bool → f64 |
| `brier_score` (metrics.rs:55) | probs, labels → f64 |
| `log_loss` (metrics.rs:75) | probs, labels → f64 |
| `roc_curve` (curves.rs:120) | `drop_intermediate: bool` → {fpr, tpr, thresholds} |
| `pr_curve` (curves.rs:162) | → {precision, recall, thresholds} |
| `calibration_curve{,_with_conf_level}` (curves.rs:208,227) | n_bins, conf_level → bins {bin, mean_pred, frac_pos, n, conf_low, conf_high} (Wilson) |
| `auc_null_quantile` (auc_null.rs:51) | n_pos, n_neg, prob → f64 (exact qwilcox/mn) |
| `auc_null_p_value` (auc_null.rs:88) | auc, n_pos, n_neg → f64 |
| `IsotonicCalibrator` (calibration.rs:30) | `fit(scores, labels)`, `from_parts(x,y)`, `calibrate(_one)`; pub fields x, y |
| `PlattCalibrator` (calibration.rs:139) | `fit`, `calibrate(_one)`; pub fields a, b |

### 3.13 metrics (all MISSING)

| Upstream | Options / output |
|---|---|
| `confusion_matrix<T: Ord>` (metrics/classification.rs:87) | labels: Vec<T>, counts: Vec<Vec<u64>> |
| `classification_metrics<T>` + `ClassificationOptions{average: Average<T>, zero_division}` (classification.rs:149,28) | `Average::{Binary(pos_label), Macro, Micro, Weighted}` (classification.rs:11) → n, accuracy, precision, recall, f1, specificity, balanced_accuracy, mcc, cohen_kappa, confusion |
| `regression_metrics` (metrics/regression.rs:54) | n, mae, mse, rmse, mape, smape, median_ae, r2, explained_variance, max_error |
| `ndcg_at_k` (metrics/ranking.rs:62) | relevance, score, k → f64 |
| `ranking_metrics<Q>` + `RankingOptions{k, min_relevance, include_no_feedback}` (ranking.rs:164,11) | per-query averaged ndcg, map, mrr, precision, recall, hit_rate, n_queries |

### 3.14 survival (all MISSING)

| Upstream | Options / output |
|---|---|
| `kaplan_meier` + `KmConfType::{Log,LogLog,Plain}` (kaplan_meier.rs:77,10) | time, event: bool, conf_type, conf_level → per-time {time, n_risk, n_event, n_censor, survival, std_err, std_err_log, conf_low, conf_high} + n |
| `log_rank<G: Ord>` (log_rank.rs:36) | time, event, group → per-group {group, n, observed, expected} + chisq, df, p_value |

### 3.15 multivariate (all MISSING)

| Upstream | Notes |
|---|---|
| `pca`, `pca_with_options(PcaOptions{scale})` (pca.rs:195,229) | `Pca{center, scale, sdev, rotation, explained_variance_ratio}` (pca.rs:9) |
| `Pca::transform(data, n_components)` (pca.rs:40) | scores |
| `Pca::reconstruct` (pca.rs:111) | reconstructed rows |
| `Pca::reconstruction_error` (pca.rs:139) | per-row error |
| `Pca::n_components_for_variance(share)` (pca.rs:82) | sklearn `searchsorted+1` rule |

### 3.16 monitoring (all MISSING)

| Upstream | Notes |
|---|---|
| `fit_reference(scores, labels, &CbpeOptions{calibration: CbpeCalibration::{Isotonic,Platt,None}, threshold})` (cbpe.rs:325,46,32) | → `CbpeModel` |
| `fit_reference_with_predictions(scores, predictions, labels, calibration)` (cbpe.rs:344) | user-supplied predicted labels |
| `CbpeModel::estimate(scores)` (cbpe.rs:431) | → `CbpeEstimate`: n + 10 × `MetricEstimate{value, sampling_error, lower_confidence, upper_confidence}` (roc_auc, f1, precision, recall, specificity, accuracy, TP, FP, FN, TN) |
| `CbpeModel::estimate_with_predictions` (cbpe.rs:438) | |
| `CbpeModel::realized(scores, labels)` (cbpe.rs:496) | → `RealizedPerformance` |
| `realized_performance(scores, predictions, labels)` (cbpe.rs:506) | free function |
| `CbpeModel::from_parts` / `Calibrator::{Identity,Isotonic,Platt}` / `CbpeSamplingComponents` (cbpe.rs:413,64,94) | persistence (15 sampling components) |
| `fit_reconstruction(reference, &ReconstructionOptions{n_components: ComponentSelection::{VarianceShare,Fixed}, scale, impute_nan})` (reconstruction.rs:152,39,28) | → `ReconstructionModel` |
| `ReconstructionModel::row_errors` (reconstruction.rs:254) | per-row |
| `ReconstructionModel::chunk_error` (reconstruction.rs:264) | → {n, value, std, sampling_error, lower/upper_confidence} |
| `reconstruction_thresholds(reference_chunk_values, &ThresholdMethod)` (reconstruction.rs:290) | → `ThresholdBand` |
| `threshold_band(values, &ThresholdMethod::{StandardDeviation,Constant,Relative}{lower,upper}, &ValueLimits{lower,upper,override_with_none})` + `ThresholdBand::alert` (thresholds.rs:137,9,52,87) | NannyML thresholds |

### 3.17 drift (all MISSING, 35)

| # | Upstream (file:line) | Options |
|---|---|---|
| 1 | `binned_proportions` (binning.rs:174) | `Binning::{Auto,Sturges,Quantile(n),Categorical}` (binning.rs:15) |
| 2 | `category_proportions<T: Ord>` (binning.rs:241) | categorical |
| 3 | `zero_fill` / `ZeroFill::{Evidently,Constant(eps)}::apply` (binning.rs:305,265,285) | |
| 4–6 | `psi`, `psi_categorical`, `psi_from_proportions` (psi.rs:59,84,22) | binning, zero_fill |
| 7–9 | `kl_divergence`, `kl_divergence_categorical`, `kl_divergence_from_proportions` (kl.rs:63,82,23) | binning, base, zero_fill |
| 10–13 | `jensen_shannon`, `jensen_shannon_categorical`, `jensen_shannon_from_proportions`, `jensen_shannon_divergence_from_proportions` (js.rs:108,121,67,37) | binning, base. The two `_from_proportions` variants return the distance and the divergence. |
| 14–16 | `hellinger`, `hellinger_categorical`, `hellinger_from_proportions` (hellinger.rs:62,83,22) | binning |
| 17–18 | `tvd_test<T>`, `tvd_test_numeric` (tvd.rs:70,136) | n_permutations, seed → TvdResult |
| 19–20 | `z_test<T>`, `z_test_numeric` (z.rs:55,95) | alternative → ZTestResult{statistic, p_value, estimate[2]} |
| 21–22 | `chisq_drift<T>`, `chisq_drift_numeric` (gof.rs:99,105) | → ChiSquareResult |
| 23–24 | `g_drift<T>`, `g_drift_numeric` (gof.rs:136,142) | → ChiSquareResult |
| 25 | `column_drift_numeric` (column.rs:463) | `DriftOptions{test: Option<DriftTest>, threshold, binning, zero_fill, n_permutations, seed}` (column.rs:200); `DriftTest` has 18 variants (column.rs:22) → ColumnDrift{test, score, threshold, drifted} |
| 26 | `column_drift_categorical<T>` (column.rs:538) | as above, categorical-capable tests |
| 27–28 | `default_drift_test_numeric`, `default_drift_test_categorical` (column.rs:269,285) | Evidently's automatic test choice |
| 29 | `dataset_drift(drifted, drift_share)` (column.rs:595) | → DatasetDrift{n_columns, n_drifted, share_drifted, dataset_drift} |
| 30 | `energy_distance_1d` (column.rs:317) | scipy's √ V-statistic, which differs from `energy_distance` (column.rs:300–305) |
| 31 | `empirical_mmd_bandwidth` (column.rs:355) | |
| 32 | `embedding_distance_drift` (embedding.rs:194) | `EmbeddingDistance::{Euclidean,Cosine,Cityblock,Chebyshev}`, `EmbeddingThreshold::{Fixed,Bootstrap{n_bootstrap,quantile,seed}}` |
| 33 | `embedding_ratio_drift` (embedding.rs:256) | component_test: DriftTest, component_threshold, threshold, seed |
| 34 | `embedding_mmd_drift` (embedding.rs:375) | EmbeddingThreshold |
| 35 | `embedding_mmd_bandwidth` (embedding.rs:344) | |

## 4. Families: gaps grouped, with estimates

Conventions used below. Stateless functions are `#[polars_expr]` builders that return a Struct.
Variable-length results are `List(Struct)`, as in `tukey_hsd` and `acf`. Two-sample inputs are two
columns, and each column has its nulls and NaNs dropped (`_drop_missing`, nonparametric.py:472), so
null padding lets reference and current samples differ in length. Fit-then-apply objects are PyO3
classes, as in the `src/pymodels` pattern. Static options are literals or kwargs (kwargs as in
`regression_surface.rs:136`).

### A. Field gaps and small options on existing tests. Effort **M**

- **Scope.** About 20 additive output-field changes (the PARTIAL rows in §3.1–3.11). Four new
  functions: `wasserstein_distance`, `wasserstein_test`, `mmd_test_nd`, and optionally `rank`.
  A `kernel=` option on `mmd_test`. `sample_indices` on the three bootstrap classes.
- **API shape.** Append fields to the existing structs:
  - `ttest_ind`/`ttest_paired`/`yuen_test`/`brunner_munzel`: `df, estimate(s), ci_lower, ci_upper`
  - `brown_forsythe`: `df1, df2`
  - `kruskal_wallis`: `df`
  - `dagostino`: `z_skewness, z_kurtosis`
  - `clark_west`: `p_value_two_sided`
  - `model_confidence_set`: `eliminated_models, step_p_values`
  - TOST: `lower_statistic, lower_p_value, upper_statistic, upper_p_value, df`
  - `distance_cor`: `dcov, dvar_x, dvar_y`
  - ANOVA extras: `group_means` (List) and the corrected dfs
  - `chisq_*`: `expected` and `residuals` as `List(List(f64))`

  `mmd_test(kernel="gaussian"|"laplacian"|"linear"|"polynomial", bandwidth, degree, scale, offset)`.
  `mmd_test_nd(x_cols, y_cols, …)` mirrors `energy_distance_nd`.
- **Breaking change.** In `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef`,
  the `statistic` field holds the SE. Add `se, z, ci_lower, ci_upper` and keep `statistic` for one
  deprecation cycle, or fix it now and mention it in the changelog.
- **Fixtures.** The upstream R refs already exist for each of these (wilcoxon CI, `rm_sphericity`,
  `icc_ttest_boot`, `pca_mmd`, Wasserstein in `drift_reference.csv`). polars-statistics' own
  parity tests already cover most of the parent functions.
- **Dependencies.** None.

### B. Classification scores and curves. Effort **M**

- **Functions (8).** `auc`, `brier_score`, `log_loss`, `roc_curve(drop_intermediate=True)`,
  `pr_curve`, `calibration_curve(n_bins=10, conf_level=0.95)`, `auc_null_p_value`,
  `auc_null_quantile`.
- **Output schemas.**
  - The three scores: Float64 scalar, or `{estimate, n_pos, n_neg}`.
  - `roc_curve`: `List(Struct{threshold, fpr, tpr})`.
  - `pr_curve`: `List(Struct{threshold, precision, recall})`.
  - `calibration_curve`: `List(Struct{bin, mean_pred, frac_pos, n, ci_lower, ci_upper})`.
  - `auc_null_*`: elementwise like `ptukey`.
- **Inputs.** The labels are booleans. Accept bool or 0/1 and add `pos_label=` for other values.
- **Fixtures.** `R/data/curves_ts_surv_reference.csv` (pROC, sklearn rules) and
  `partial_auc_reference.csv` (qwilcox).
- **Dependencies.** None.

### C. Metric suites. Effort **M**

- **Functions (5).**
  - `confusion_matrix(y_true, y_pred)` → `Struct{labels: List(str), counts: List(List(u64))}`,
    or long format `List(Struct{true, pred, count})`.
  - `classification_metrics(y_true, y_pred, average="binary"|"macro"|"micro"|"weighted",
    pos_label=None, zero_division=0.0)` → flat struct of the 9 metrics. Leave out the confusion
    matrix, or nest it.
  - `regression_metrics(y_true, y_pred)` → struct of 10 metrics.
  - `ndcg_at_k(relevance, score, k)`.
  - `ranking_metrics(query, relevance, score, k=10, min_relevance=None,
    include_no_feedback=False)` → struct.
- **Awkward.** The `T: Ord` labels and `Average::Binary(T)`. Cast labels to String (as posthoc does
  with groups), or use the integer physical codes for Categorical, and pass `pos_label` as a string
  literal. `ranking_metrics` takes a query column inside one expression; that fits
  `group_by(model).agg(...)`.
- **Fixtures.** `metrics_sklearn_reference.csv` (sklearn, yardstick, evidently).
- **Dependencies.** None. CBPE in family G reuses the same metric definitions.

### D. Survival: Kaplan–Meier and log-rank. Effort **S**

- **Functions (2).**
  - `kaplan_meier(time, event, conf_type="log", conf_level=0.95)` →
    `List(Struct{time, n_risk, n_event, n_censor, survival, std_err, ci_lower, ci_upper})`.
  - `log_rank(time, event, group)` → `Struct{statistic(chisq), df, p_value,
    groups: List(Struct{group, n, observed, expected})}`.
- **Fixtures.** `curves_ts_surv_reference.csv` (`survival::survfit`, `survdiff`).
- **Overlap.** anofox-regression's AFT is already exposed. Kaplan–Meier is the natural non-parametric
  companion. Check that the name does not collide if regression's KM is ever exposed.

### E. Univariate drift. Effort **L**

The 31 upstream functions (#1–31) collapse to about 12 Python builders by dispatching on dtype
(numeric vs String/Categorical) and on a `proportions=True` flag for the `_from_proportions` forms:

- **Distance builders.** `psi`, `kl_divergence`, `jensen_shannon`, `hellinger`, each with
  `(reference, current, binning="auto"|"sturges"|"quantile"|"categorical", n_bins=,
  zero_fill="evidently"|float, base=)`. Output: `{statistic, divergence, n_bins, n_reference,
  n_current}`.
- **Tests.** `tvd_test`, `drift_z_test`, `chisq_drift`, `g_drift`.
- **Column-level.** `column_drift(reference, current, test=None|"ks"|…18…, threshold=None,
  binning, zero_fill, n_permutations, seed)` → `{test: str, score, threshold, drifted}`.
  `test=None` applies Evidently's default rule, which is `default_drift_test_*`; return the chosen
  test name.
- **Dataset-level.** `dataset_drift(drifted_bool_col, drift_share=0.5)`, plus a convenience
  `drift_report(ref_df, cur_df, columns)` in Python that unpivots the columns and runs
  `column_drift` over them.
- **Helpers.** `binned_proportions` → `List(Struct{bin, reference, current})`.
- **Awkward.** A reference sample and a current sample of different lengths. Support both the
  two-column, null-padded form (the current convention) and a long form `column_drift(value,
  is_reference=pl.col("period") == "ref")`. In the long form the reference rows sit in the same
  group. That is the natural Polars layout for `group_by(feature)` after an unpivot. It cannot do
  "one reference compared with many current chunks" in a single `group_by(chunk)`; for that, see
  the params-as-literals design in §5.
- **Fixtures.** `drift_reference.csv` covers every function (philentropy, transport, prop.test,
  chisq.test, scipy).
- **Dependencies.** Family A's `wasserstein_*`. Several `DriftTest` variants reuse the KS, AD, CvM,
  ES, MW and t tests, which are already exposed.

### F. Embedding drift. Effort **M**

- **Functions (4).** `embedding_distance_drift(ref_cols|ref_array, cur_cols|cur_array,
  metric="euclidean", threshold=float|"bootstrap", n_bootstrap=100, quantile=0.95, seed)`,
  `embedding_ratio_drift(…, component_test="wasserstein", component_threshold, threshold=0.2)`,
  `embedding_mmd_drift`, `embedding_mmd_bandwidth`. Output: `{method, score, threshold, drifted}`.
- **Awkward.** The inputs are matrices. Accept a list of columns, as `energy_distance_nd(x_cols,
  y_cols)` already does, and also an `Array(f64, d)` / `List(f64)` column. Embeddings usually
  arrive as one array column. Upstream wants the rows as `&[Vec<f64>]`.
- **Fixtures.** The `emb` case in `drift_reference.csv`.
- **Dependencies.** The matrix-input helper is shared with families A (`mmd_test_nd`) and G (PCA).

### G. Calibrators, PCA and monitoring (CBPE, reconstruction drift, thresholds). Effort **XL**

- **Classes (5).**
  - `IsotonicCalibrator`, `PlattCalibrator`: `fit(scores, labels)`, `calibrate(scores)`,
    `to_dict()`, `from_parts`/`from_dict`. Name note: `Isotonic` already exists as a regression
    class, so keep the `*Calibrator` suffix.
  - `PCA(scale=False)`: `fit(X)` and the properties `center_`, `scale_`, `sdev_`, `rotation_`,
    `explained_variance_ratio_`; `transform(X, n_components)`, `reconstruct`,
    `reconstruction_error`, `n_components_for_variance(share)`.
  - `CBPE(calibration="isotonic", threshold=0.5)`: `fit(scores, labels[, predictions])`,
    `estimate(scores[, predictions])` → dict/DataFrame, `realized(scores, labels)`,
    `to_dict()`/`from_dict()` covering the 15 sampling components.
  - `ReconstructionDrift(n_components=0.65 | int, scale=True, impute_nan=True)`:
    `fit(reference)`, `row_errors(X)`, `chunk_error(X)`, `thresholds(reference_chunk_values,
    method)`.
- **Expressions (about 6).**
  - Stateless: `threshold_band(values, method="std"|"constant"|"relative", lower, upper,
    clamp_lower, clamp_upper, override_with_none)` → `{lower, upper}`, and
    `realized_performance(scores, predictions, labels)` → struct.
  - Fitted-state applied per chunk: `calibrate_platt(scores, a, b)`,
    `calibrate_isotonic(scores, x, y)`, `cbpe_estimate(scores, model=CBPE)`,
    `reconstruction_error(cols, model=ReconstructionDrift)`. These are generated by each class's
    `.expr(...)` method; see §5.
  - Optional one-shot `pca(cols, n_components, scale)`, which returns per-row scores as
    `List(f64)` or `Array`.
- **Output schemas.** Make `cbpe_estimate` a flat struct with `<metric>_value`,
  `<metric>_sampling_error`, `<metric>_lower` and `<metric>_upper` for the 10 metrics, plus `n`.
  The alternative is a nested `Struct{value, sampling_error, lower_confidence, upper_confidence}`
  per metric. Nested matches upstream, but flat matches the house style.
  `chunk_error` returns `{n, value, std, sampling_error, lower, upper}`.
- **Fixtures.** `monitoring_nannyml_reference.csv` and `monitoring_r_reference.csv` (NannyML
  CBPE, thresholds, DataReconstructionDriftCalculator), `pca_mmd_reference.csv` (prcomp), and the
  calibrator rows in `metrics_sklearn_reference.csv`.
- **Dependencies.** The calibrators come before CBPE (`Calibrator` enum), and PCA comes before
  reconstruction. Uses the threshold_band semantics. Shares metric definitions with family C and
  the matrix-input helper with family F.

### X. Optional / won't-do candidates

- `PermutationEngine` (closure) and an arbitrary-statistic `bootstrap_ci`. They would need a Python
  callback under the GIL inside the plugin, which breaks the plugin model and is slow. If they are
  wanted, offer them only as PyO3 class methods that take a numpy-vectorised Python callable;
  otherwise mark them won't-do.
- The unified `TestResult` (test_result.rs:58). Possibly `ps.as_test_result(struct_col)` in pure
  Python, or a `tidy=` flag. It is cosmetic and not needed for coverage.
- `rank`: Polars-native `rank("average")` is equivalent, so document that instead.

| Family | New Python fns / classes | Modified | Fixtures upstream | Effort |
|---|---|---|---|---|
| A field gaps + small | 3–4 fns, 3 methods | ~20 outputs | yes (R) | M |
| B classification curves/scores | 8 fns | — | yes (pROC/R/sklearn) | M |
| C metric suites | 5 fns | — | yes (sklearn/yardstick/evidently) | M |
| D survival | 2 fns | — | yes (survival) | S |
| E univariate drift | ~12 fns (+1 Python helper) | — | yes (philentropy/transport/R) | L |
| F embedding drift | 4 fns | — | yes (R) | M |
| G calibrators + PCA + monitoring | 5 classes + ~6 fns | — | yes (NannyML/R/sklearn) | XL |

## 5. Awkward-to-expose items and proposed designs

1. **Stateful fit-then-apply objects** (calibrators, PCA, CBPE, ReconstructionModel). Every
   upstream model has public fields and `from_parts`, so the fitted state is a small set of plain
   numbers: Platt has (a, b); isotonic has (x, y); CBPE has the calibrator, the threshold and 15
   sampling components; reconstruction has the PCA fields, `n_components` and `impute_nan`.
   **Design: params-as-literals.** A PyO3 class fits on the reference data (numpy or Series), and
   `model.expr("score")` returns a plugin expression whose serde kwargs carry the fitted
   parameters. The plugin rebuilds the model with `from_parts` and applies it per group, so
   `df.group_by("chunk").agg(cbpe.expr("score"))` works with one shared reference.
   `to_dict`/`from_dict` give persistence. A one-shot expression with an `is_reference` mask can
   cover the single-group case.
2. **Categorical / generic `T: Ord` inputs** (drift categorical, z/tvd/chisq/g drift, confusion
   matrix, `Average::Binary`, log-rank groups, ranking queries). Cast to String inside the wrapper,
   as `tukey_hsd`/`dunn_test` already do. Integer and Categorical columns go to String or their
   physical codes. Return label lists as `List(str)`.
3. **Reference vs current samples of unequal length.** Keep the existing two-column, null-dropped
   convention, and add an `is_reference` long-form overload for drift. The long form is the
   idiomatic Polars layout after an unpivot.
4. **Matrices and embeddings** (n-d MMD, embedding drift, PCA, reconstruction). One shared helper
   should accept `list[str]` columns (precedent: `energy_distance_nd`) or a single
   `Array(f64, d)`/`List(f64)` column, and build `Vec<Vec<f64>>` rows.
5. **Variable-length outputs** (ROC/PR/calibration curves, KM table, binned proportions, confusion
   matrix). Return `List(Struct)` in long format, as `tukey_hsd` does. `ps.unnest`/`explode` then
   gives a tidy frame.
6. **Closures** (PermutationEngine, generic `bootstrap_ci`): see family X. Do not put them on the
   expression path.

## 6. Recommended milestone ordering

1. **Milestone 1: Close existing-surface gaps (family A, plus D as a quick win).** This is small,
   low-risk and mostly additive. It fixes the misleading `statistic`=SE mapping in the
   association/kappa outputs and makes the expressions match the PyO3 classes (t-test, Yuen and
   Brunner–Munzel CIs). It adds Wasserstein and n-d/multi-kernel MMD, which family E needs.
   Kaplan–Meier and log-rank are self-contained and fit here.
2. **Milestone 2: Performance evaluation (families B + C).** Stateless and fully fixture-backed.
   They establish the label and `pos_label` conventions that CBPE reuses.
3. **Milestone 3: Univariate drift (family E).** The largest stateless block. It needs the
   categorical-input and `is_reference` conventions and builds on Milestone 1's Wasserstein.
4. **Milestone 4: Monitoring stack (families G + F).** Calibrators → PCA → ReconstructionDrift →
   threshold_band → CBPE, then embedding drift on the shared matrix-input helper. Build the
   params-as-literals pattern once, on the calibrators, before CBPE.
5. **Backlog: family X.** Decide whether these are won't-do.

When all of this ships, coverage is 157/160 upstream capabilities. Left out: `PermutationEngine`,
arbitrary-closure `bootstrap_ci` and `rank` (native Polars). `TestResult` is outside the count.
