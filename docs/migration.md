# Migration Guide

This page documents API changes that require you to update existing code, with
old-vs-new examples side by side.

## Upgrading from 0.14 to 0.15

0.15.0 adds API (the rms toolkit; see the [New in 0.15.0](API_REFERENCE.md#new-in-0150)
index) and changes one behaviour:

| Area | What changed | What to do |
|------|--------------|------------|
| Formulas with a repeated term | A term that appears twice (`a * b + a`) is now kept once, as in R. Before, `ps.terms` raised and the `*_formula` builders fitted the column twice (an aliased column). | Nothing, unless you relied on the duplicate column. |
| Spline terms in interactions | `rcs(x, 4) * z`, `rcs(x, 4):z` and `%ia%` used to raise; they now expand to their product columns. | Nothing. |

## Upgrading from 0.11 to 0.14

0.12.0 and 0.13.0 were not published; their work ships in 0.14.0. 0.14.0 is an additive
release: no existing function, class, default or output field changed, and the backing
crates (`anofox-statistics` 0.10.1, `anofox-regression` 0.12.2) are the same as in 0.11.
Upgrading needs no code changes. What is new:

| Area | What is new | Where |
|------|-------------|-------|
| Model evaluation | `auc`, `brier_score`, `log_loss`, `roc_curve`, `pr_curve`, `calibration_curve`, `auc_null_quantile`, `auc_null_p_value`, `confusion_matrix`, `classification_metrics`, `regression_metrics`, `ndcg_at_k`, `ranking_metrics`, and Harrell's `concordance`, `rcorr_cens`, `lrm_stats`, `val_prob`, `gini_md`, `effective_sample_size`, `r2_measures`, `nagelkerke_r2` | [Model Evaluation](api/tests/evaluation.md) |
| Ordinal outcomes | `Ordinal` (`rms::orm` / `MASS::polr`) and `ContinuationRatio` classes; `ordinal`, `ordinal_summary`, `ordinal_predict`, `ordinal_predict_proba`, `ordinal_po_test`, `continuation_ratio`, `continuation_ratio_summary`, `continuation_ratio_predict` | [Ordinal & Multi-class](api/regression/ordinal.md) |
| Multi-class outcomes | `MultinomialLogistic` class; `multinomial_logistic`, `multinomial_logistic_predict` | [Ordinal & Multi-class](api/regression/ordinal.md#multinomial-logistic-regression) |
| Longitudinal data | `GLS` class (`nlme::gls`); `gls`, `gls_summary`, `gls_predict` | [GLS](api/regression/gls.md) |
| Causal mediation | `Mediation` class (`mediation::mediate`); `mediate`, `mediate_summary` | [Causal Mediation](api/regression/mediation.md) |
| Data drift | `psi`, `kl_divergence`, `jensen_shannon`, `hellinger`, `binned_proportions`, `tvd_test`, `drift_z_test`, `chisq_drift`, `g_drift`, `column_drift`, `dataset_drift`, `energy_distance_1d`, `empirical_mmd_bandwidth`; the `drift_report` helper | [Data Drift](api/tests/drift.md) |
| Model monitoring | `IsotonicCalibrator`, `PlattCalibrator`, `PCA`, `ReconstructionDrift`, `CBPE` classes; `calibrate`, `pca_transform`, `pca_reconstruct`, `pca_reconstruction_error`, `reconstruction_error`, `reconstruction_row_errors`, `cbpe_estimate`, `threshold_band`, `threshold_alert`, `realized_performance`, `embedding_distance_drift`, `embedding_ratio_drift`, `embedding_mmd_drift`, `embedding_mmd_bandwidth` | [Model Monitoring](api/tests/monitoring.md) |
| Regression splines | `rcs`, `rcs_knots`, `rcs_restate`, `lsp`, `bspline`, `bspline_knots`; formula terms `rcs()`, `lsp()`, `bs()`; `Terms` / `terms()` | [Regression Splines & Terms](api/regression/splines.md) |
| Response transformations | `box_cox`, `box_cox_transform`, `box_cox_inverse`, `smearing_estimate`; `Areg` class and `areg` (`Hmisc::areg`) | [Response Transformations](api/regression/transform.md) |

One convention to know for the new ordinal and multi-class expressions: String outcomes
are coded in sorted order and `pl.Enum` outcomes in category order; the classes take
string labels with an optional `levels=` order.

## Upgrading from 0.10 to 0.11

0.11.0 adds API and removes none: existing calls keep working, and the backing crates
(`anofox-statistics` 0.10.1, `anofox-regression` 0.12.2) are unchanged. New output fields
are appended after the existing ones, so code that reads fields by name or position keeps
working. One output changes meaning:

| Area | What changed | What to do |
|------|--------------|------------|
| `cohen_kappa` | `statistic` held the standard error; it is now the z statistic `kappa / se`. The SE moved to the new `se` field, followed by a 95% Wald `ci_lower` / `ci_upper`. | Read the SE from `se`, not `statistic`. |
| `cramers_v`, `phi_coefficient`, `contingency_coef` | `statistic` was always NaN and still is (no upstream test statistic); `se`, `ci_lower`, `ci_upper` are new and NaN. | Nothing, unless you relied on the field order (the new fields come after `p_value`). |
| Cohen's kappa SE | The SE is upstream's approximation and differs from `psych::cohen.kappa`'s Fleiss–Cohen–Everitt SE. | Treat kappa's `statistic`, `p_value` and interval as approximate; use R for exact Fleiss–Cohen–Everitt inference. |
| Test and ANOVA outputs | Many structs gain trailing fields (t-test means and CIs, ANOVA means and rows, TOST one-sided tests, `chisq_test` `expected` / `residuals`, …). | Code that unnests the whole struct gets extra columns; select the fields you need. |

## Upgrading from 0.9 to 0.10

0.10.0 adds API but removes none from Python: existing calls keep working. Some
**outputs and defaults change**, because the backing crates (`anofox-statistics` 0.10.1,
`anofox-regression` 0.12.2) fixed bugs and now match R or scikit-learn more closely. If
you store results or compare them against earlier runs, check these:

| Area | What changed | What to do |
|------|--------------|------------|
| `spa_test` / `mspe_adjusted` | `p_value_consistent` and `p_value_upper` were **swapped** before 0.10; now `p_value_consistent <= p_value_upper`. `statistic` is Hansen's studentized statistic (about √n smaller). | Code that read one column as the other gets the right value by name now; re-check stored thresholds on `statistic`. |
| `model_confidence_set` | Follows `MCS::MCSprocedure` (shared bootstrap indices, running-max p-values). | `mcs_p_value` and `included_models` can differ from 0.9. |
| `elastic_net` / `ElasticNet` | Returned a soft-thresholded ridge fit; now the elastic-net solution by coordinate descent. | Coefficients change for every fit with `alpha > 0` and `lambda > 0`. |
| `PenalizedGLM` | `model_info["model_type"]` is `"glm"` (was `"penalized_glm"`); `vcov` no longer applies the dispersion twice. | Update code that branches on `model_type`. |
| `condition_number` | `severity` labels use the scale-free Belsley–Kuh–Welsch condition index. | Labels can change for designs whose columns differ in scale; the `condition_number` field is still the raw κ. |
| PyModels with NaN | `fit` drops rows with NaN in `X` or `y` (R `na.omit`) instead of raising or returning NaN coefficients. | `n_observations`, `residuals` and `fitted_values` cover complete cases only. Polars expressions still follow `null_policy`. |
| GLM tolerance | `NegativeBinomial`, `Probit`, `Cloglog` and `Tweedie` default to `tol=1e-8` (was 1e-6), R's default. | Estimates move in the 5th–6th significant digit; pass `tol=1e-6` for the old setting. |
| `LmDynamic` / `lm_dynamic` | `max_models` defaults to 4096 (was 64). | Fits with 7 or more predictors no longer fail. |
| Python polars | Supported range is `polars>=1.10,<3`. | Upgrade polars if you are on an older 1.x release. |

Other corrected outputs: `pairwise_t_test` confidence intervals (no longer NaN), ICC(2,·)
intervals, one-sided `TTestInd`/`TTestPaired` intervals, `semi_partial_cor` with several
covariates, repeated-measures Huynh–Feldt ε, exact one-sided rank tests, Poisson
standard errors, PSpline fits and several GLM details. The
[changelog](https://github.com/DataZooDE/polars-statistics/blob/main/CHANGELOG.md) lists
each change and the reference it now matches.

## `icc`: single-column → matrix input

**Affected version:** the `icc` contract changed when real ICC computation landed.
Earlier releases exposed a stub that accepted a single value column and a raters
column and returned all-`NaN`. The current API takes **one column per rater** —
subjects are rows — and returns values validated against R's `irr::icc()`.

### The change

Previously ICC was called with a long-format value/rater pair (and produced no real
output). It now takes a **wide** layout: one column per rater, stacked internally
into a subjects × raters matrix.

=== "Old (long format, stub — all NaN)"

    ```python
    # Long format: one value column, one rater id column.
    # This returned an all-NaN struct and should be migrated.
    df_long = pl.DataFrame({
        "score":  [1.0, 1.1, 0.9, 2.0, 2.1, 2.2, 3.0, 2.9, 3.1],
        "rater":  ["r1", "r2", "r3", "r1", "r2", "r3", "r1", "r2", "r3"],
        "subject": [1, 1, 1, 2, 2, 2, 3, 3, 3],
    })
    result = df_long.select(ps.icc("score", "rater"))   # ← no longer valid
    ```

=== "New (wide format, one column per rater)"

    ```python
    # Wide format: one column per rater, rows are subjects.
    df_wide = pl.DataFrame({
        "rater1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "rater2": [1.1, 2.1, 2.9, 4.2, 5.1],
        "rater3": [0.9, 2.2, 3.1, 3.8, 5.0],
    })
    result = df_wide.select(
        ps.icc("rater1", "rater2", "rater3", icc_type="icc3").alias("reliability")
    )
    print(ps.struct_to_dict(result))
    ```

    ```text
    {'icc': 0.9937, 'f_value': 475.89, 'df1': 4.0, 'df2': 8.0,
     'p_value': 1.53e-09, 'ci_lower': 0.9688, 'ci_upper': 0.9993,
     'n_subjects': 5, 'n_raters': 3}
    ```

### Migrating your data

If your data is long (one row per subject × rater), pivot it to wide before calling
`icc`:

```python
df_wide = df_long.pivot(values="score", index="subject", on="rater")
result = df_wide.select(
    ps.icc("r1", "r2", "r3", icc_type="icc2").alias("reliability")
)
```

The default `icc_type` is `"icc2"` (two-way random, absolute agreement). The
returned struct fields are `icc`, `f_value`, `df1`, `df2`, `p_value`, `ci_lower`,
`ci_upper`, `n_subjects`, `n_raters`. See the
[correlation reference](api/tests/correlation.md#icc) for the full ICC-type table
and interpretation guidance.

## `with_intercept` → `add_intercept`

**Deprecated in:** 0.7.0. **Still works:** yes — with a `FutureWarning`.
**Removal:** not scheduled.

Every regressor and expression that previously took a `with_intercept` keyword now
prefers a single `add_intercept` keyword. The two mean exactly the same thing; the
rename gives one consistent name across the whole API (expressions *and* classes).

The old keyword continues to work for backward compatibility but emits a
`FutureWarning`:

```text
FutureWarning: Parameter 'with_intercept' is deprecated and will be removed in a
future release. Use 'add_intercept' instead.
```

### The change

=== "Old (still works, warns)"

    ```python
    from polars_statistics import OLS

    model = OLS(with_intercept=True).fit(X, y)          # class
    df.select(ps.ols("y", "x", with_intercept=False))   # expression
    ```

=== "New (preferred)"

    ```python
    from polars_statistics import OLS

    model = OLS(add_intercept=True).fit(X, y)           # class
    df.select(ps.ols("y", "x", add_intercept=False))    # expression
    ```

### Timeline

| Version | Status of `with_intercept` |
|---------|----------------------------|
| ≤ 0.6.0 | Only supported keyword |
| **0.7.0** | Deprecated; `add_intercept` preferred; old keyword still works with `FutureWarning` |
| Future | May be removed in a future **major** release; **no removal is scheduled** |

!!! note "Passing both is an error"
    Supplying `with_intercept` *and* `add_intercept` in the same call raises an
    error — they'd otherwise conflict. Pass exactly one (prefer `add_intercept`).

### Silencing the warning during migration

If you need to suppress the `FutureWarning` while you update a large codebase:

```python
import warnings

warnings.filterwarnings(
    "ignore",
    message="Parameter 'with_intercept' is deprecated.*",
    category=FutureWarning,
)
```

Prefer fixing the call sites — a project-wide find/replace of `with_intercept=` →
`add_intercept=` is usually all it takes.

## See Also

- [Correlation & Reliability reference](api/tests/correlation.md) — full `icc` documentation
- [sklearn Migration](sklearn-migration.md) — porting scikit-learn workflows
- [API Conventions](api/conventions.md) — keyword and return conventions
