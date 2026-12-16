---
name: polars-statistics-results
description: Consume polars-statistics expression results — extract struct fields, unnest result columns, call to_dict() and summary() on PyModel classes, handle PyRuntimeError for unfitted models, or work with the typed .pyi API.
version: "0.14.1"
user-invocable: false
---

## Overview

Expression functions such as `df.select(ps.ttest_ind("a", "b"))` and
`df.group_by(...).agg(ps.ols("y", "x"))` return **Polars Struct columns**, not Python
objects. The `polars_statistics.results` module provides two helpers — `unnest` and
`struct_to_dict` — that give Struct columns the same one-call ergonomics that fitted PyModel
classes have. PyModel classes (e.g. `OLS`, `TTestInd`) additionally expose `.to_dict()`,
`.summary()`, and `.is_fitted()` as universal introspection methods.

**Two orthogonal result surfaces:**

- **Expression results** — Polars Struct columns from `df.select(...)` /
  `df.group_by(...).agg(...)`. Unpack with `ps.unnest()`, `ps.struct_to_dict()`, or native
  Polars `.struct.field()` / `.unnest()`.
- **PyModel results** — fitted objects with named property access (`.coefficients`,
  `.r_squared`, etc.) plus `.to_dict()`, `.summary()`, and `.is_fitted()`.

---

## When to use this skill

Route here when the user asks about:
- How to extract fields from a Struct result column (e.g. `p_value`, `r_squared`)
- Using `ps.unnest()` or `ps.struct_to_dict()` to unpack expression results
- What `.to_dict()`, `.summary()`, or `.is_fitted()` do on a fitted model
- The `PyRuntimeError("Model not fitted")` error and how to guard against it
- Which fields a specific expression returns (output-struct field reference)
- The typed `.pyi` stub file for property return types
- How to tidy up per-group regression coefficients from a `group_by` aggregation

For the full expression API (signatures, parameters) see the family-specific skills listed
in **See also** at the bottom.

---

## API Reference

### `ps.unnest` — flatten a result Struct into flat columns

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.unnest(
    df: pl.DataFrame,
    column: str | None = None,
    *,
    prefix: str | None = None,
    keep_others: bool = True,
) -> pl.DataFrame
```

[Source: python/polars_statistics/results.py]

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | `pl.DataFrame` | required | DataFrame containing the result Struct column |
| `column` | `str \| None` | `None` | Name of the Struct column to flatten. Auto-detected when `None` and exactly one Struct column exists |
| `prefix` | `str \| None` | `None` | If given, every produced field is renamed `f"{prefix}{field}"` to disambiguate two struct results unnested into the same frame |
| `keep_others` | `bool` | `True` | If `True`, non-struct columns are preserved alongside the flattened fields. If `False`, only the flattened struct fields are returned |

**Returns:** `pl.DataFrame` with the struct fields promoted to top-level columns.

**Auto-detection rules:**
- `column=None` + exactly one Struct column → auto-selects it
- `column=None` + zero Struct columns → raises `ValueError: No Struct column found to unnest`
- `column=None` + two or more Struct columns → raises `ValueError: Multiple Struct columns found (...); pass column= to pick one`

---

### `ps.struct_to_dict` — convert a result Struct into a Python dict

```python
# verify: skip -- function signature reference (not runnable Python; type annotations in call context)
ps.struct_to_dict(
    df: pl.DataFrame,
    column: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]]
```

[Source: python/polars_statistics/results.py]

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | `pl.DataFrame` | required | DataFrame containing the result Struct column |
| `column` | `str \| None` | `None` | Name of the Struct column. Auto-detected when `None` and exactly one Struct column exists |

**Returns:**
- `dict[str, Any]` — when the Struct column has exactly one row (the common case for a
  whole-frame test such as `df.select(ps.ttest_ind(...))`)
- `list[dict[str, Any]]` — when the Struct column has multiple rows (e.g. a per-group
  aggregation); one dict per row

**Auto-detection rules:** same as `unnest` — raises `ValueError` on 0 or 2+ Struct columns
when `column=None`.

---

### Native Polars struct access (without helpers)

When you need only a single field, or when working in a lazy pipeline, the native Polars
struct API is more efficient than the helper functions:

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "b": [2.0, 2.5, 3.5, 4.5, 5.5, 7.0],
})

# Access one field from a whole-frame result:
p_val = df.select(ps.ttest_ind("a", "b").alias("t"))["t"].struct.field("p_value")

# Unnest all fields using native Polars (no alias needed if single struct column):
flat = df.select(ps.ttest_ind("a", "b").alias("t")).unnest("t")
assert "statistic" in flat.columns and "p_value" in flat.columns

# Inline field extraction inside a select/with_columns:
r = df.select(ps.ttest_ind("a", "b").alias("t")).with_columns(
    pl.col("t").struct.field("statistic").alias("t_stat"),
    pl.col("t").struct.field("p_value").alias("p"),
)
assert "t_stat" in r.columns and "p" in r.columns
```

**Per-group aggregation — explode + unnest pattern:**

When `group_by().agg()` produces a `List[Struct]` column (e.g. from `ols_summary`), the
pattern is `.explode(col).unnest(col)`:

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(1)
df = pl.DataFrame({
    "group": ["A"] * 30 + ["B"] * 30,
    "y":     rng.normal(5, 1, 60).tolist(),
    "x":     rng.normal(2, 0.5, 60).tolist(),
})

# ols_summary returns List[Struct{term, estimate, std_error, statistic, p_value}]
coef_df = (
    df.group_by("group")
    .agg(ps.ols_summary("y", "x").alias("coef"))
    .explode("coef")
    .unnest("coef")
)
# Result columns: group, term, estimate, std_error, statistic, p_value
assert set(["group", "term", "estimate", "std_error", "statistic", "p_value"]).issubset(coef_df.columns)
```

---

### Universal PyModel methods

Every PyModel class (fitted or unfitted) exposes three universal introspection methods:

| Method | Return type | Description |
|--------|-------------|-------------|
| `.summary()` | `str` | Human-readable coefficient / statistics table |
| `.to_dict()` | `dict` | Machine-readable mapping of all result fields |
| `.is_fitted()` | `bool` | Returns `True` if `.fit()` has been called; `False` otherwise |

These are available on all 44 PyModel classes including `OLS`, `Ridge`, `ElasticNet`,
`TTestInd`, `MannWhitneyU`, `Logistic`, `ALM`, `Aid`, and every other class in the library.

**`model_info` (0.8.0):** every PyModel class whose fitted type implements `HasModelInfo`
(OLS, WLS, Ridge, ElasticNet, LARS, every GLM class, `GLMM`, `PenalizedGLM`, `AFT`, and more)
exposes `model_info -> dict` — `{"model_type": str, "family": str | None, "link": str}`.
`family` is `None` for non-likelihood estimators (`OLS`, `Ridge`, `Quantile`, ...). Since
0.8.0, `.to_dict()` also includes `model_info` as one of its keys.

**`.augment(x, y, residual_type=None)` (0.8.0, LOO keys 0.10.0):** `OLS`, `WLS`
(`weights=None` additionally), `Logistic`, `Probit`, `Cloglog`, `LogisticRegression`,
`Poisson`, `NegativeBinomial`, `Tweedie`, and `Gamma` expose per-observation diagnostics as a
`dict` of numpy arrays. The keys, in the order they are returned, are `fitted`, `residual`,
`resid_type` (the resolved residual type, a `str`), `std_residual`, `stud_residual`,
`leverage`, `cooks_d`, `dffits`, `loo_residual`, `loo_fitted`, `approx_loo_fitted`,
`approx_loo_residual`. These are the eleven fields of the `ps.augment` expression's Struct
plus `resid_type`. The exact `loo_*` pair is filled for OLS/WLS and NaN for GLMs. The one-step
`approx_loo_*` pair is filled for GLMs and NaN for OLS/WLS. The dict always describes exactly
what that instance was fit with. See `polars-statistics-regression` for the full
model-by-model semantics.

**`.predict_se(x, level=0.95, interval="confidence", scale="response")` (0.10.0):** `OLS`,
`WLS`, `Ridge`, `Logistic`, `Probit`, `Cloglog`, `Poisson`, `NegativeBinomial`, `Tweedie`,
and `Gamma` return a `dict` (R `predict.lm` / `predict.glm(se.fit = TRUE)`):

| Key | Type | Meaning |
|-----|------|---------|
| `fit` | `numpy.ndarray` | Predicted mean (on `scale`) |
| `se_fit` | `numpy.ndarray` | Standard error of the fitted mean |
| `lower`, `upper` | `numpy.ndarray` | Interval bounds at `level` (`interval="prediction"` adds σ² for linear models) |
| `df` | `float` | t degrees of freedom; `inf` for GLMs (normal quantile) |
| `residual_scale` | `float \| None` | σ for linear models; `None` for GLMs |
| `level`, `interval`, `scale` | `float`, `str`, `str` | Echo of the arguments used |

```python
from polars_statistics import OLS, Logistic
import numpy as np

rng = np.random.default_rng(0)
X = rng.standard_normal((60, 2))
y = 1.0 + 2.0 * X[:, 0] - X[:, 1] + rng.standard_normal(60)
out = OLS().fit(X, y).predict_se(X[:3], level=0.9, interval="prediction")
assert set(out) == {"fit", "se_fit", "lower", "upper", "df", "residual_scale",
                    "level", "interval", "scale"}
assert out["df"] == 57.0 and out["se_fit"].shape == (3,)

yb = (X[:, 0] > 0).astype(float)
yb[:5] = 1 - yb[:5]   # avoid perfect separation
g = Logistic().fit(X[:, :1], yb).predict_se(X[:3, :1])
assert g["df"] == float("inf") and g["residual_scale"] is None
```

**Guarding fitted-property access:**

Accessing a fitted property (`.coefficients`, `.r_squared`, `.p_value`, etc.) on a model
that has not yet been fitted raises a `PyRuntimeError` with the message
"Model not fitted". Always guard with `is_fitted()` or wrap in `try/except` when access
is conditional:

```python
from polars_statistics import OLS
import numpy as np

rng = np.random.default_rng(42)
X = rng.standard_normal((50, 2))
y = X[:, 0] * 2.0 + X[:, 1] * -1.0 + rng.standard_normal(50) * 0.3

m = OLS(add_intercept=True)
# m.r_squared  # would raise PyRuntimeError — not yet fitted

m.fit(X, y)
if m.is_fitted():                 # safe guard
    print(m.r_squared)
    print(m.summary())
    d = m.to_dict()               # {'coefficients': [...], 'r_squared': ..., ...}
```

---

### Output struct field reference

| Expression | Key output fields |
|------------|-------------------|
| `ttest_ind`, `ttest_paired` | `statistic`, `p_value`, `df`, `mean_x`, `mean_y`, `ci_lower`, `ci_upper` (trailing since 0.11.0; paired: `mean_x` = mean difference, `mean_y` NaN) |
| `ttest_1samp` (0.10.0) | `statistic`, `df`, `p_value`, `estimate` (sample mean), `ci_lower`, `ci_upper` (infinite bound for one-sided), `cohens_d` |
| `brown_forsythe` | `statistic`, `p_value`, `df1`, `df2` (trailing since 0.11.0) |
| `yuen_test` | `statistic`, `p_value`, `df`, `diff`, `trimmed_mean_x`, `trimmed_mean_y`, `ci_lower`, `ci_upper` (trailing since 0.11.0; two-sided CI) |
| `mann_whitney_u`, `wilcoxon_signed_rank` | `statistic`, `p_value`, `estimate`, `ci_lower`, `ci_upper` (`estimate`/`ci_lower`/`ci_upper` are `NaN` unless `conf_level` is given) |
| `kruskal_wallis` | `statistic`, `p_value`, `df` (trailing since 0.11.0) |
| `brunner_munzel` | `statistic`, `p_value`, `df`, `estimate`, `ci_lower`, `ci_upper` (trailing since 0.11.0; CI `NaN` unless `alpha` is given) |
| `shapiro_wilk` | `statistic`, `p_value` |
| `dagostino` | `statistic`, `p_value`, `z_skewness`, `z_kurtosis` (trailing since 0.11.0) |
| `pearson`, `spearman`, `kendall` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `distance_cor` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n`, `dcov`, `dvar_x`, `dvar_y` (last three trailing since 0.11.0; CI always `NaN`; `n_permutations=0` gives a placeholder `p_value` of 1.0) |
| `icc` | `icc`, `f_value`, `df1`, `df2`, `p_value`, `ci_lower`, `ci_upper`, `n_subjects`, `n_raters` |
| `binom_test`, `prop_test_one`, `prop_test_two` | `estimate`, `statistic`, `p_value`, `ci_lower`, `ci_upper`, `n` |
| `chisq_test`, `g_test`, `mcnemar_test` | `statistic`, `p_value`, `df`, `n`; then `expected` (`chisq_test`, `g_test`) and `residuals` (`chisq_test`) as `list[list[f64]]` (0.11.0) |
| `chisq_goodness_of_fit` | `statistic`, `p_value`, `df`, `n`, `expected`, `residuals` (`list[f64]` per category, trailing since 0.11.0) |
| `fisher_exact` | `statistic` (sample odds ratio `ad/bc`), `p_value`, `ci_lower`, `ci_upper` (Woolf interval) |
| `fisher_exact_conditional` | `statistic` (conditional MLE odds ratio), `p_value`, `ci_lower`, `ci_upper` (exact conditional interval) |
| `cohen_kappa`, `cramers_v`, `phi_coefficient`, `contingency_coef` | `estimate`, `statistic` (z; **was the SE before 0.11.0**), `p_value`, `se`, `ci_lower`, `ci_upper` (last three trailing since 0.11.0). Only `cohen_kappa` fills the test fields; the other three are NaN apart from `estimate` |
| `cohens_d`, `cohens_d_one_sample`, `rank_biserial`, `matched_pairs_rank_biserial`, `rank_biserial_from_u` | `estimate` |
| `jarque_bera` | `statistic`, `p_value`, `skewness`, `kurtosis`, `n` |
| `bootstrap_mean_ci`, `bootstrap_ci` | `estimate`, `se`, `ci_lower`, `ci_upper`, `conf_level`, `n_bootstrap` |
| `energy_distance` | `statistic`, `p_value` |
| `mmd_test`, `mmd_test_nd` | `statistic`, `p_value`, `bandwidth` (trailing since 0.10.0: the kernel bandwidth actually used; NaN for the linear / polynomial kernels) |
| `wasserstein_distance` | `distance` |
| `wasserstein_test` | `distance`, `distance_normed`, `p_value` |
| `ks_test_2sample`, `cvm_test_2sample` (0.10.0) | `statistic`, `p_value`, `exact` (`Boolean`: which p-value was computed) |
| `ad_test_ksamp` (0.10.0) | `ad` (Anderson-Darling criterion, kSamples `AD`), `statistic` (standardized `T.AD`), `p_value` |
| `epps_singleton_test` (0.10.0) | `statistic` (`W`), `p_value`, `df` (`UInt32`, rank of the covariance) |
| `acf`, `pacf` (0.10.0) | `lags` (`List[UInt32]`), `values` (`List[Float64]`), `conf_bound` (`qnorm(0.975)/sqrt(n)`), `n` — `acf` lags start at 0 (`values[0] == 1`), `pacf` lags start at 1 |
| `ljung_box`, `box_pierce` (0.10.0) | `statistic`, `df`, `p_value` |
| `kaplan_meier` (0.11.0) | `time` (`List[Float64]`), `n_risk`, `n_event`, `n_censor` (`List[UInt32]`), `survival`, `std_err`, `ci_lower`, `ci_upper` (`List[Float64]`), `n` (`UInt32`), `std_err_log` (`List[Float64]`) — parallel lists, one entry per distinct time; explode all list fields together |
| `log_rank` (0.11.0) | `statistic` (chi-squared), `df`, `p_value`, `groups` (`List[String]`, sorted labels), `n` (`List[UInt32]`), `observed`, `expected` (`List[Float64]`) |
| `durbin_watson_test` (0.10.0) | `statistic`, `p_value` |
| `breusch_pagan`, `white_test` (0.10.0) | `statistic`, `df`, `p_value` |
| `nested_f_test` (0.10.0) | `f_statistic`, `df1`, `df2`, `p_value`, `rss_reduced`, `rss_full`, `adj_r_squared_reduced`, `adj_r_squared_full`, `n_observations` |
| `anova_table` (0.10.0) | per-term lists `term`, `df`, `sum_sq`, `mean_sq`, `f_statistic`, `p_value`, then scalars `residual_df`, `residual_sum_sq`, `residual_mean_sq`, `n_observations` — one row; use `.explode("term", "df", ...)` on the unnested frame for a tidy table |
| `detect_separation` (0.10.0) | `separated` (`Boolean`), `infinite` (`List[Float64]`, intercept first; `±inf` for diverging coefficients, else 0), `direction` (`List[Float64]`, separating direction; all 0 without separation) |
| `spa_test`, `mspe_adjusted` | `statistic`, `p_value_consistent`, `p_value_upper`, `best_model_idx`, `p_value_lower` (trailing since 0.10.0, Hansen's SPA_l) |
| `model_confidence_set` | `included_models` (`List[UInt32]`), `mcs_p_value`, `mcs_p_values` (`List[Float64]`, per model), `elimination_order` (`List[UInt32]`, worst first) — trailing since 0.10.0 — then (0.11.0) `eliminated_models` (`List[UInt32]`), `step_p_values` (`List[Float64]`, raw p-value per tested step) |
| TOST functions | `estimate`, `ci_lower`, `ci_upper`, `bound_lower`, `bound_upper`, `tost_p_value`, `equivalent`, `alpha`, `n`, then (0.11.0) `lower_statistic`, `lower_p_value`, `upper_statistic`, `upper_p_value`, `df` (`NaN` for proportion, Wilcoxon and bootstrap TOST) |
| `one_way_anova` | `statistic`, `df_between`, `df_within`, `p_value`, `ss_between`, `ss_within`, `ms_between`, `ms_within`, `eta_squared`, `n_groups`, then (0.11.0) `group_sizes` (`List[UInt32]`), `group_means` (`List[Float64]`), `grand_mean`, `ss_total` |
| `two_way_anova` | `a_ss`, `a_df`, `a_ms`, `a_f`, `a_p_value`, `b_ss`, `b_df`, `b_ms`, `b_f`, `b_p_value`, `ab_ss`, `ab_df`, `ab_ms`, `ab_f`, `ab_p_value`, `residual_ss`, `residual_df`, `residual_ms`, `grand_mean`, `n`, then (0.11.0) `levels_a`, `levels_b`, `total_ss`, `total_df`, `total_ms`, `cell_means` (`List[List[Float64]]`, rows = levels of A), `marginal_means_a`, `marginal_means_b` (`List[Float64]`) |
| `repeated_measures_anova` | `ws_f`, `ws_df`, `ws_ss`, `ws_ms`, `ws_p_value`, `error_df`, `error_ss`, `error_ms`, `mauchly_w`, `mauchly_p_value`, `gg_epsilon`, `gg_p_value`, `hf_epsilon`, `hf_p_value`, `grand_mean`, then (0.11.0) `subjects_ss`, `subjects_df`, `subjects_ms`, `mauchly_chi_square`, `mauchly_df`, `gg_df_num`, `gg_df_den`, `hf_df_num`, `hf_df_den`, `condition_means`, `subject_means` (`List[Float64]`) |
| `ols` | `intercept`, `coefficients`, `r_squared`, `adj_r_squared`, `mse`, `rmse`, `f_statistic`, `f_pvalue`, `aic`, `bic`, `n_observations` |
| `ols_predict` | `ols_prediction`, `ols_lower`, `ols_upper` (prefix customizable with `name=`); with `se=True` (0.10.0) a trailing `ols_se` |
| `wls_predict`, `logistic_predict`, `poisson_predict`, `tweedie_predict`, `probit_predict`, `cloglog_predict`, `gamma_predict` (0.11.0), `negative_binomial_predict` (`se=` since 0.11.0) | `{name}_prediction`, `{name}_lower`, `{name}_upper`; with `se=True` (0.10.0) a trailing `{name}_se` (standard error of the fitted mean; delta method on the response scale for GLMs) |
| `ols_summary` | `List[Struct{term, estimate, std_error, statistic, p_value}]` — use `.explode().unnest()` |
| `penalized_glm` | `intercept`, `coefficients`, `deviance`, `null_deviance`, `pseudo_r_squared`, `log_likelihood`, `aic`, `bic`, `dispersion`, `theta`, `accuracy`, `has_separation`, `iterations`, `converged`, `n_observations` (15 fields) |
| `penalized_glm_summary`, `aft_summary` | `List[Struct{term, estimate, std_error, statistic, p_value, ci_lower, ci_upper}]` (widened 7-field tidy summary; `aft_summary` rows are `intercept`/`x1..xp`/`log_scale`, the last omitted for `distribution="exponential"`) — use `.explode().unnest()` |
| `aft` | `intercept`, `coefficients`, `scale`, `log_likelihood`, `null_log_likelihood`, `aic`, `bic`, `iterations`, `converged`, `n_observations`, `n_events`, `n_censored` (12 fields) |
| `penalized_glm_predict` | `penalized_glm_prediction`, `penalized_glm_lower`, `penalized_glm_upper` (prefix customizable with `name=`; `lower`/`upper` are `NaN` unless `interval="confidence"` (0.11.0), which fills a confidence interval for the mean at `level=` using `vcov_type=`) |
| `aft_predict_quantile`, `aft_predict_median`, `aft_predict_survival`, `aft_predict_cdf` | `{name}_prediction`, `{name}_lower`, `{name}_upper` (default `name` is the function name, e.g. `aft_predict_survival_prediction`; `lower`/`upper` always `NaN`) |
| `aft_predict_survival_curve(times=)`, `aft_predict_quantiles(probs=)` (0.11.0) | Bare `List[Float64]` per row (no Struct): S(t) at each of `times`, or the survival-time quantile at each of `probs`, in argument order |
| `coxph` (0.11.0) | `coefficients`, `std_errors`, `z_values`, `p_values`, `hazard_ratios`, `robust_std_errors` (`List[Float64]`; `robust_std_errors` is an empty list without `cluster=`), `log_likelihood`, `null_log_likelihood`, `lr_test`, `lr_p_value`, `wald_test`, `wald_p_value`, `score_test`, `score_p_value`, `concordance` (Harrell's C), `dxy`, `r_squared` (`rms::cph`), `df`, `n_observations`, `n_events`, `iterations` (`UInt32`), `converged` (`Boolean`). No intercept |
| `coxph_summary` (0.11.0) | `List[Struct{term, estimate, std_error, statistic, p_value, ci_lower, ci_upper}]` — `estimate` is the log hazard ratio (exponentiate for HR and its CI); robust SEs when `cluster=` is given |
| `coxph_predict` (0.11.0) | `coxph_predict_prediction`, `coxph_predict_lower`, `coxph_predict_upper` (prefix from `name=`). `type="lp"` / `"risk"`: bounds `NaN`; `type="survival"` at `t=`: S(t) with `survfit.coxph` limits at `conf_level` |
| `cox_zph` (0.11.0) | per-term lists `term` (`List[String]`), `chisq`, `df` (`List[UInt32]`), `p_value`, then scalars `global_chisq`, `global_df`, `global_p_value` (R `cox.zph`) |
| `quantile_summary` | `List[Struct{term, estimate, std_error, statistic, p_value}]`; `std_error`/`statistic`/`p_value` are `NaN` by default and filled with `se="nid"`, `"iid"` or `"boot"` (0.11.0, quantreg `summary.rq`) |
| `quantile_predict` | `quantile_prediction`, `quantile_lower`, `quantile_upper`; bounds `NaN` unless `interval="confidence"` (0.11.0, `se=` / `level=`) |
| `quantile_process` (0.11.0) | `List[Struct{tau, term, estimate, std_error, statistic, p_value, conf_low, conf_high}]` — one element per (tau, term); inference fields `NaN` unless `se=` is given |
| `lm_dynamic_predict` | `lm_dynamic_prediction`, `lm_dynamic_lower`, `lm_dynamic_upper`; bounds `NaN` unless `interval="confidence"` / `"prediction"` (0.11.0) |
| `gamma` (0.11.0) | `intercept`, `coefficients`, `aic`, `bic`, `n_observations` (as `poisson`); `gamma_summary` is the 5-field tidy `List[Struct]` |
| `logistic_regression` | `intercept`, `coefficients`, `aic`, `bic`, `n_observations`, then (0.11.0) `std_errors`, `z_values`, `p_values`, `conf_interval_lower`, `conf_interval_upper` (`List[Float64]`), `intercept_std_error`, `intercept_p_value` — the trailing fields are always present but empty lists / `NaN` unless `compute_inference=True` |
| `lr_test` (0.11.0) | `statistic`, `df` (`UInt32`), `p_value`, `deviance_reduced`, `deviance_full`, `dispersion`, `n_observations` |
| `glm_score_test` (0.11.0) | `statistic`, `df` (`UInt32`), `p_value`, `z` (`List[Float64]`, per added term), `n_observations` |
| `profile_confint` (0.11.0) | `estimate`, `lower`, `upper` (`List[Float64]`, intercept first), `n_observations` |
| `ps.wald_test(beta, vcov, contrast)` (0.11.0) | Not an expression — returns a Python `dict`: `statistic`, `df`, `p_value`, `f_statistic`, `df_residual` (the last two `None` unless `df_residual=` is given) |
| `generalized_vif` | `gvif` (`List[Float64]`), `n_groups`, then (0.11.0) `df` (`List[UInt32]`, columns per group) and `adjusted_gvif` (`GVIF^(1/(2 df))`, R `car::vif`) |
| `variance_decomposition` (0.11.0) | `eigenvalue`, `condition_index` (`List[Float64]`), `proportions` (`List[List[Float64]]`, one inner list per eigenvalue, one entry per column incl. the intercept; each column sums to 1 over eigenvalues), `n_observations` (R `olsrr::ols_eigen_cindex`) |
| `tukey_hsd`, `pairwise_t_test`, `dunn_test` | `List[Struct{group1, group2, n1, n2, estimate, statistic, df, p_value, p_adj, ci_lower, ci_upper}]` — one row per group pair; use `.explode().unnest()`; `dunn_test`'s `df`/`ci_lower`/`ci_upper` are `NaN`; `pairwise_t_test`'s `ci_lower`/`ci_upper` are real intervals since 0.10.0 (infinite bound for one-sided) |
| `p_adjust`, `ptukey`, `qtukey` | Bare `Float64` (no Struct wrapper, `returns_scalar=False`) — same length as the input column |
| `augment` | `Struct{fitted, residual, std_residual, stud_residual, leverage, cooks_d, dffits, loo_residual, loo_fitted, approx_loo_fitted, approx_loo_residual}` — one row per input row (`returns_scalar=False`, like the `*_predict` expressions). The four `loo` fields are trailing since 0.10.0: `loo_residual`/`loo_fitted` are exact for `ols`/`wls` and NaN for GLMs; `approx_loo_*` are one-step GLM approximations and NaN for `ols`/`wls` |
| `eb_shrink` | `Struct{shrunken, shrunken_se, weight, mu, mu_se, tau_squared, i_squared, q, n_groups}` — one row per input row; `mu`/`mu_se`/`tau_squared`/`i_squared`/`q`/`n_groups` are whole-sample scalars repeated on every row |

**Note on `ols_predict` naming:** the prefix of the three prediction fields matches the
`name=` kwarg you pass: `ps.ols_predict("y", "x", name="fitted")` produces
`fitted_prediction`, `fitted_lower`, `fitted_upper` (plus `fitted_se` with `se=True`).

**List-valued fields (`anova_table`, `acf`, `pacf`, `detect_separation`,
`model_confidence_set`, `kaplan_meier`, `log_rank`, and in 0.11.0 `cox_zph`,
`profile_confint`, `generalized_vif`, `variance_decomposition`, `coxph`):** these return one Struct row whose fields are lists. Unnest, then
explode the parallel list columns together:

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(0)
x1, x2 = rng.standard_normal(60), rng.standard_normal(60)
df = pl.DataFrame({"y": 1 + 2 * x1 - x2 + rng.standard_normal(60), "x1": x1, "x2": x2})

tab = (
    df.select(ps.anova_table("y", "x1", "x2").alias("a"))
    .unnest("a")
    .explode("term", "df", "sum_sq", "mean_sq", "f_statistic", "p_value")
)
assert tab["term"].to_list() == ["x1", "x2"]
assert tab["residual_df"].to_list() == [57, 57]   # scalars are repeated per term

acf = df.select(ps.acf("y", max_lag=3).alias("r")).unnest("r").explode("lags", "values")
assert acf["lags"].to_list() == [0, 1, 2, 3] and acf["values"][0] == 1.0

pred = df.select(ps.ols_predict("y", "x1", "x2", se=True, name="p").alias("p")).unnest("p")
assert pred.columns == ["p_prediction", "p_lower", "p_upper", "p_se"]

# 0.11.0 survival results: explode the parallel lists together
surv = pl.DataFrame({"time": [5.0, 8.0, 8.0, 12.0, 15.0, 20.0], "event": [1, 1, 0, 1, 0, 1]})
km = (
    surv.select(ps.kaplan_meier("time", "event").alias("km"))
    .unnest("km")
    .explode("time", "n_risk", "n_event", "n_censor", "survival", "std_err",
             "ci_lower", "ci_upper", "std_err_log")
)
assert km["time"].to_list() == [5.0, 8.0, 12.0, 15.0, 20.0]
assert km["n_risk"].to_list() == [6, 5, 3, 2, 1]

cox_df = df.with_columns(pl.col("y").exp().alias("tt"), pl.lit(1).alias("ev"))
zph = cox_df.select(ps.cox_zph("tt", "ev", "x1", "x2").alias("z")).unnest("z")
assert zph["term"].to_list() == [["x1", "x2"]] and zph["global_df"][0] == 2
```

---

### Model-family output fields (0.14.0: ordinal, multinomial, GLS, mediation)

Fields are `Float64` unless noted; `List` means `List[Float64]`. Per-coefficient lists keep
the order shown; summary rows name predictors positionally (`x1..xp`), not by column.

| Expression | Output fields |
|------------|---------------|
| `ordinal` | `labels` (`List[String]`), `levels` (level values, or codes `0..k-1` for String/Enum), `counts` (weighted), `intercepts` (`k-1`, rms::orm), `thresholds` (`= -intercepts`, MASS::polr `zeta`), `intercept_std_errors`, `coefficients`, `std_errors`, `z_values`, `p_values`, `robust_std_errors` (intercepts first; `[]` without `cluster=`) — all `List`; `log_likelihood`, `null_log_likelihood`, `lr_chisq`, `lr_df` (effective d.f., `Float64`), `lr_p_value`, `aic`, `n_observations`, `iterations` (`UInt32`), `converged` (`Boolean`) |
| `ordinal_summary`, `continuation_ratio_summary`, `gls_summary`, `mediate_summary` | `List[Struct{term, estimate, std_error, statistic, p_value, ci_lower, ci_upper}]` (7-field). Terms: ordinal `y>=<label>` per intercept then `x1..xp`; CR its `terms`; GLS `intercept`, `x1..xp`; mediation `acme`, `ade`, `total`, `prop_mediated` |
| `ordinal_po_test` | `statistic`, `df` (`UInt32`, `len(columns) * (k-2)`), `p_value` |
| `ordinal_predict`, `gls_predict` | `{name}_prediction`, `{name}_lower`, `{name}_upper` (default `name` = function name); per row. `ordinal_predict(type="lp")` bounds `NaN` |
| `ordinal_predict_proba`, `continuation_ratio_predict`, `multinomial_logistic_predict` | `{name}_class` (`String`, most probable label), `{name}_probabilities` (`List`, level / class order); per row. Default `name`: `ordinal_proba`, `continuation_ratio_predict`, `multinomial_predict`. CR `type="conditional"` gives `k-1` probabilities |
| `continuation_ratio` | `labels`, `terms` (`List[String]`: `Intercept`, `cohort=y>=<label>`, `x1..xp`, `x<j>:cohort=y>=<label>`), `levels`, `coefficients`, `std_errors`, `z_values`, `p_values` (`List`), `log_likelihood`, `aic`, `n_observations`, `iterations` (`UInt32`), `converged` (`Boolean`) |
| `multinomial_logistic` | `classes` (`List[String]`), `class_values` (`List`), `coefficients` (`List[List[Float64]]`: 1 row for 2 classes, else one row per class summing to 0), `intercepts` (`List`), `log_likelihood`, `objective`, `accuracy` (training), `n_observations`, `iterations` (`UInt32`), `converged` (`Boolean`). No SEs |
| `gls` | `coefficients` (intercept first), `std_errors`, `t_values`, `p_values`, `conf_interval_lower`, `conf_interval_upper`, `correlation_params` (+ `_lower`, `_upper`), `variance_params` (+ `_lower`, `_upper`) — all `List` (`[]` when the structure has no parameter); `sigma`, `sigma_lower`, `sigma_upper`, `log_likelihood`, `aic`, `bic`, `df_residual`, `n_params`, `n_observations`, `n_groups`, `iterations` (`UInt32`), `converged` (`Boolean`) |
| `mediate` | for each of `acme`, `ade`, `total`, `prop_mediated`: the estimate, `{effect}_std_error`, `{effect}_statistic` (Sobel only, else `NaN`), `{effect}_p_value`, `{effect}_ci_lower`, `{effect}_ci_upper`; then `a`, `b`, `c_prime`, `r_squared_mediator`, `r_squared_outcome`, `n_observations`, `n_sims` (`UInt32`, 0 for Sobel) |

The classes expose the same names as properties (`Ordinal.thresholds`, `GLS.correlation_params`,
`MultinomialLogistic.classes`, ...); methods are `Ordinal.vcov_sandwich()`, `.cluster_vcov()`,
`.score_contributions()`, `.proportional_odds_test()`, `.predict_*()`; `GLS.residuals(type)`,
`.var_cov_intervals()` (dict `correlation`, `variance`, `sigma`), `.variogram()` (dict `variog`,
`dist`, `n_pairs`); `Mediation.effects()` (dict of per-effect dicts); `ContinuationRatio.cr_setup()`;
`MultinomialLogistic.decision_function()`, `.score()`. `vcov` is a property on `Ordinal`,
`ContinuationRatio` and `GLS` (none on `MultinomialLogistic` / `Mediation`).

```python
import numpy as np
import polars as pl
import polars_statistics as ps

rng = np.random.default_rng(5)
n = 150
d = pl.DataFrame({"grade": rng.choice(["lo", "mid", "hi"], n), "x": rng.normal(size=n),
                  "id": np.repeat(np.arange(30), 5), "y": rng.normal(size=n)})
d = d.with_columns(pl.col("grade").cast(pl.Enum(["lo", "mid", "hi"])))

fit = d.select(ps.ordinal("grade", "x").alias("f")).unnest("f")
assert fit["labels"][0].to_list() == ["lo", "mid", "hi"] and fit["robust_std_errors"][0].len() == 0
assert fit["thresholds"][0].to_list() == [-a for a in fit["intercepts"][0]]

proba = d.with_columns(ps.ordinal_predict_proba("grade", "x").alias("p")).unnest("p")
assert proba["ordinal_proba_probabilities"].list.len().unique().to_list() == [3]

tidy = d.select(ps.gls_summary("y", "x", group="id", correlation="ar1").alias("s"))
assert tidy.explode("s").unnest("s")["term"].to_list() == ["intercept", "x1"]

mn = d.select(ps.multinomial_logistic("grade", "x").alias("m"))["m"][0]
assert len(mn["coefficients"]) == 3 and abs(sum(r[0] for r in mn["coefficients"])) < 1e-8
```

---

### Typed `.pyi` API

The file `python/polars_statistics/_polars_statistics.pyi` contains complete type stubs
for all 45 PyModel classes. It is the authoritative source for:

- Property return types (e.g. `.coefficients -> numpy.ndarray`, `.r_squared -> float`)
- Method signatures including optional vs. required parameters
- `fit()` overloads — e.g. `WLS.fit(x, y, weights)` (three args) vs. the standard two-arg form

When the installed `.pyi` and this cheat-sheet differ, the `.pyi` takes precedence — it is
generated from the shipped Rust extension and reflects the exact runtime surface.

---

## Worked Examples

### Example 1: Whole-frame test — auto-detect and struct_to_dict

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "control":   [4.2, 3.8, 5.1, 4.6, 3.9, 4.1],
    "treatment": [5.5, 6.1, 5.8, 6.3, 5.9, 6.0],
})

# One struct column -> auto-detected; 1 row -> returns dict
result = df.select(ps.ttest_ind("control", "treatment").alias("t"))
d = ps.struct_to_dict(result, "t")
print(d)
# {'statistic': <float>, 'p_value': <float>}

print(f"p = {d['p_value']:.4f}")
```

### Example 2: unnest with auto-detect (single Struct column)

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 9.0]})

result = df.select(ps.pearson("a", "b").alias("cor"))

# Auto-detect: one struct column, no column= needed
flat = ps.unnest(result)
print(flat.columns)
# ['estimate', 'statistic', 'p_value', 'ci_lower', 'ci_upper', 'n']
print(flat["estimate"][0])
```

### Example 3: Multiple struct columns — pass column= explicitly

After a `group_by().agg()` that produces two struct columns, `ps.unnest(result)` would
raise `ValueError: Multiple Struct columns found`. Pass `column=` to specify which one:

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(42)
df = pl.DataFrame({
    "group":   ["A"] * 30 + ["B"] * 30,
    "y":       rng.normal(5, 1, 60).tolist(),
    "x":       rng.normal(2, 0.5, 60).tolist(),
    "control": rng.normal(3, 1, 60).tolist(),
})

# Two struct result columns per group
agg = df.group_by("group").agg(
    ps.ttest_ind("y", "control").alias("t"),
    ps.ols("y", "x").alias("reg"),
)

# Must specify column= because two Struct columns exist
t_flat = ps.unnest(agg, "t")
reg_flat = ps.unnest(agg, "reg")

# Or use prefix= to merge both into one frame:
merged = ps.unnest(agg, "t", prefix="t_")
merged = ps.unnest(merged, "reg", prefix="reg_")
print(merged.columns)
# ['group', 't_statistic', 't_p_value', 'reg_intercept', 'reg_coefficients', ...]
```

### Example 4: Per-group coefficient table — explode + unnest

`ols_summary` returns `List[Struct]` (one row per coefficient). Use `.explode().unnest()`:

```python
import polars as pl
import polars_statistics as ps
import numpy as np

rng = np.random.default_rng(7)
df = pl.DataFrame({
    "region": ["N"] * 40 + ["S"] * 40,
    "sales":  rng.normal(100, 10, 80).tolist(),
    "price":  rng.normal(50, 5, 80).tolist(),
    "promo":  rng.normal(0, 1, 80).tolist(),
})

coef_df = (
    df.group_by("region")
    .agg(ps.ols_summary("sales", "price", "promo").alias("coef"))
    .explode("coef")
    .unnest("coef")
)
print(coef_df.columns)
# ['region', 'term', 'estimate', 'std_error', 'statistic', 'p_value']
print(coef_df.filter(pl.col("term") == "price"))
```

### Example 5: PyModel to_dict and summary

```python
from polars_statistics import OLS
import numpy as np

rng = np.random.default_rng(99)
X = rng.standard_normal((80, 3))
y = X[:, 0] * 1.5 - X[:, 1] * 0.8 + rng.standard_normal(80) * 0.3

m = OLS(add_intercept=True).fit(X, y)

# Human-readable table
print(m.summary())

# Machine-readable dict
d = m.to_dict()
# Key order is not stable — look keys up by name
assert {"coefficients", "intercept", "r_squared", "adj_r_squared", "mse", "rmse",
        "f_statistic", "f_pvalue", "aic", "bic", "n_observations", "std_errors",
        "p_values", "model_info"} <= set(d)

# Unfitted guard
m2 = OLS()
if m2.is_fitted():             # False - safe
    print(m2.r_squared)        # never reached
```

### Example 6: Native field access and inline struct extraction

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "g": ["X"] * 20 + ["Y"] * 20,
    "a": list(range(20)) + list(range(5, 25)),
    "b": list(range(1, 21)) + list(range(3, 23)),
})
df = df.with_columns(pl.col("a", "b").cast(pl.Float64))

# Access a single field inline (no unnest needed):
p_values = (
    df.group_by("g")
    .agg(ps.ttest_ind("a", "b").alias("t"))
    .with_columns(pl.col("t").struct.field("p_value").alias("p"))
    .drop("t")
)
print(p_values)
```

---

## Gotchas / Notes

**Pass `column=` explicitly when a frame has two or more Struct columns**
After `group_by(...).agg(ps.ttest_ind(...).alias("t"), ps.ols(...).alias("reg"))` the result
has two Struct columns. Calling `ps.unnest(result)` raises
`ValueError: Multiple Struct columns found`. Pass the column name explicitly:
`ps.unnest(result, "t")`.

**Add `.alias("name")` before calling `ps.unnest()`**
Expression results are unnamed by default. If you aggregate multiple expressions in one
`group_by().agg()`, each needs an alias so `unnest` knows which struct column to expand.
`ps.unnest(result)` auto-detects the struct column only when exactly one struct column
exists in the DataFrame.

**Unfitted model access raises `PyRuntimeError`**
Calling `.coefficients`, `.r_squared`, or any other fitted property on a model before
`.fit()` raises a `PyRuntimeError`. The error message is "Model not fitted". Guard with
`.is_fitted()` before accessing any fitted property, especially when a model object is
passed around and the calling site cannot assume it has been fitted.

**`struct_to_dict` returns a list for multi-row results**
For a whole-frame test (`df.select(ps.ttest_ind(...))`), the Struct column has one row and
`struct_to_dict` returns a `dict`. For a per-group aggregation it returns `list[dict]`
(one dict per group row). Check the return type or use `unnest` when operating in a
DataFrame context.

**`ols_summary` produces `List[Struct]`, not a plain Struct**
The `ols_summary` and other `*_summary` expressions return a list of coefficient structs
(one element per term). Access them with `.explode(col).unnest(col)`, not with a plain
`.unnest(col)`. Using plain `.unnest()` will raise a type error because the column is
`List[Struct]`, not `Struct`.

**Output structs gain trailing fields — access fields by name, never by position**
Releases append new fields at the end of existing Structs. In 0.10.0: `p_value_lower` on
`spa_test`/`mspe_adjusted`, `mcs_p_values` and `elimination_order` on
`model_confidence_set`, `bandwidth` on `mmd_test`, four `loo` fields on `augment` (and the
`.augment()` dict), and `{name}_se` on `*_predict(se=True)`. Code that reads
`struct.field("p_value")`, `unnest` + column name, or a dict key keeps working. Code that
indexes by position (`row[3]`, `rows()` tuple unpacking, `zip(columns, ...)` with a
hard-coded list, or `assert df.width == 7`) breaks or silently picks the wrong value. The
same applies to PyModel dicts: `.augment()` puts `resid_type` third, not last.
0.11.0 appends many more (all additive, nothing renamed or reordered): `df` / means /
intervals on the t-tests, `yuen_test`, `brunner_munzel`, `kruskal_wallis`,
`brown_forsythe`; group / cell / marginal means on the three ANOVAs; one-sided tests on
every TOST; `expected` / `residuals` on the chi-square tests; `se` / `ci_lower` /
`ci_upper` on the association measures; `p_value_two_sided` on `clark_west`;
`eliminated_models` / `step_p_values` on `model_confidence_set`; `dcov` / `dvar_x` /
`dvar_y` on `distance_cor`; `z_skewness` / `z_kurtosis` on `dagostino`; inference fields on
`logistic_regression`; `df` / `adjusted_gvif` on `generalized_vif`.

**Association measures: `statistic` changed meaning in 0.11.0**
In `cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef`, `statistic` used to
hold the standard error; it is now the z statistic (NaN for the last three) and the SE is
in the new `se` field. Reading by name does not protect against this — code that took the
SE from `statistic` must switch to `se`.

**`with_intercept=` is deprecated — use `add_intercept=`**
The `with_intercept` parameter still works but emits a `FutureWarning`. All new code should
use `add_intercept=True/False`.

**The `.pyi` stub is authoritative for return types**
Property return types for PyModel classes (e.g. whether `.coefficients` is `list[float]` or
`numpy.ndarray`) are defined in `python/polars_statistics/_polars_statistics.pyi`. When in
doubt, consult the stub file rather than inferring from `summary()` output.

---

## See also

- polars-statistics-hypothesis-tests
- polars-statistics-anova
- polars-statistics-regression
- polars-statistics-getting-started
