# Model Evaluation

Scores, curves and metric suites for evaluating predictions, plus Harrell's predictive
accuracy indexes. New in 0.14.0. They wrap `anofox-statistics` 0.10.1 (`classification` and
`metrics`, validated against scikit-learn, pROC, yardstick and evidently) and
`anofox-regression` 0.12.2 (`diagnostics::accuracy`, validated against Hmisc, rms and
survival).

All of them are Polars expressions: use them in `select`, in `group_by().agg()` (one value
per group, e.g. per model or per month) and with `over`.

## Conventions

- **Argument order.** The observed outcome comes first, the prediction second:
  `auc(y_true, y_score)`, `concordance(y, pred)`. The survival index follows
  `kaplan_meier`: `rcorr_cens(time, event, pred)`.
- **Binary labels.** Boolean, or numeric `1` (positive class) / `0`. For any other
  encoding pass `pos_label=`; the label column is then compared with it
  (`y == pos_label`), so every other non-null value is negative. A label other than 0 / 1
  without `pos_label` raises a `ComputeError` at evaluation.
- **Class labels** (`confusion_matrix`, `classification_metrics`). Any dtype, including
  Categorical / Enum. When every label is an integral number or a boolean the labels are
  compared as integers (so `10` sorts after `2`), otherwise as strings. Labels are returned
  as strings.
- **Averaging** (`classification_metrics(average=)`):

  | `average` | Precision / recall / F1 / specificity |
  |---|---|
  | `"binary"` | of the positive class `pos_label` only (at most two classes; `pos_label` defaults to 1 for numeric / boolean labels) |
  | `"macro"` (default) | unweighted mean of the per-class values |
  | `"micro"` | from the pooled one-vs-rest counts |
  | `"weighted"` | mean weighted by the true count of each class (yardstick `macro_weighted`) |

- **Missing values.** Rows with a null label or a null / NaN score are dropped. Data that
  leaves a score undefined (no rows, one class only) gives NaN or empty lists, never an
  exception, so one bad group does not fail a `group_by`.
- **Curves** are parallel list fields; `unnest` then `explode` gives one row per point.

!!! note "One name per quantity"
    `anofox-statistics` and `anofox-regression` both implement the ROC area and the Brier
    score. `auc` uses the scikit-learn / pROC implementation and switches to
    `Hmisc::somers2` when `weights` are given, so there is no separate `somers2`.
    `brier_score` likewise switches to the weighted rms definition with `weights`.
    `concordance` is the general index for an ordered (not only binary) response.

## Binary classification scores

### `auc`

ROC area with Somers' Dxy and the exact p-value against a random classifier.

```python
ps.auc(y_true, y_score, pos_label=None, weights=None) -> pl.Expr
```

**Returns:** `Struct{auc, dxy, n_pos: u32, n_neg: u32, p_value}`. Unweighted, `auc` matches
scikit-learn `roc_auc_score` and pROC `auc` (trapezoidal rule; ties count one half).
`dxy = 2 (auc - 0.5)`. `p_value` is `P(AUC_random >= auc)` from the exact Mann-Whitney
distribution (`n_pos · n_neg <= 10000`, normal approximation beyond). With `weights`, `auc`
and `dxy` are `Hmisc::somers2(p, y, weights)` and `p_value` is NaN.

### `brier_score` / `log_loss`

```python
ps.brier_score(y_true, y_prob, pos_label=None, weights=None) -> pl.Expr  # Float64
ps.log_loss(y_true, y_prob, pos_label=None) -> pl.Expr                   # Float64
```

`brier_score` is scikit-learn `brier_score_loss`, or `Σ w (p - y)² / Σ w` with weights (the
`Brier` of `rms::lrm`). `log_loss` is scikit-learn `log_loss` with probabilities clipped to
`[ε, 1 - ε]`. Probabilities outside `[0, 1]` raise a `ComputeError`.

### `auc_null_quantile` / `auc_null_p_value`

Elementwise functions of the AUC of a random classifier (scores independent of the labels):

```python
ps.auc_null_quantile(n_pos, n_neg, prob=0.95) -> pl.Expr  # qwilcox(prob, m, n) / (m n)
ps.auc_null_p_value(auc, n_pos, n_neg) -> pl.Expr          # P(AUC_random >= auc)
```

Arguments are columns or scalars. `auc_null_quantile(..., 0.95)` is the drift threshold of a
domain classifier (evidently simulates the same quantity). Invalid arguments give NaN.

## Curves

```python
ps.roc_curve(y_true, y_score, pos_label=None, drop_intermediate=True) -> pl.Expr
ps.pr_curve(y_true, y_score, pos_label=None) -> pl.Expr
ps.calibration_curve(y_true, y_prob, n_bins=10, conf_level=0.95, pos_label=None) -> pl.Expr
```

| Function | Returns | Matches |
|---|---|---|
| `roc_curve` | `Struct{thresholds, fpr, tpr}` (lists), first point `(0, 0)` at `+inf` | scikit-learn `roc_curve`; `drop_intermediate=False` gives `pROC::coords(roc, "all")` |
| `pr_curve` | `Struct{thresholds, precision, recall}` (lists), by increasing threshold, ending at `(1, 0)` | scikit-learn `precision_recall_curve`; its end point has no threshold there and gets `+inf` here |
| `calibration_curve` | `Struct{bin: list[u32], mean_pred, frac_pos, n: list[u32], ci_lower, ci_upper}` | scikit-learn `calibration_curve(strategy="uniform")`, plus a Wilson interval per bin; empty bins omitted |

```python
roc = (
    df.group_by("model")
    .agg(ps.roc_curve("y", "score").alias("roc"))
    .unnest("roc")
    .explode(["thresholds", "fpr", "tpr"])
)
```

## Metric suites

### `confusion_matrix`

```python
ps.confusion_matrix(y_true, y_pred) -> pl.Expr
```

**Returns:** `Struct{labels: list[str], counts: list[list[u64]]}`; `counts[i][j]` is the
number of rows with true label `labels[i]` predicted as `labels[j]` (scikit-learn
`confusion_matrix`).

### `classification_metrics`

```python
ps.classification_metrics(
    y_true, y_pred,
    average: str = "macro",      # "binary", "macro", "micro", "weighted"
    pos_label=None,              # positive class for "binary"
    zero_division: float = 0.0,  # value for a 0/0 precision or recall
) -> pl.Expr
```

**Returns:** `Struct{n: u32, accuracy, precision, recall, f1, specificity,
balanced_accuracy, mcc, cohen_kappa}`. Accuracy, balanced accuracy, MCC and Cohen's kappa
do not depend on `average`.

### `regression_metrics`

```python
ps.regression_metrics(y_true, y_pred) -> pl.Expr
```

**Returns:** `Struct{n: u32, mae, mse, rmse, mape, smape, median_ae, r2,
explained_variance, max_error}`. `mape` and `smape` are fractions, not percentages.

### `ndcg_at_k` / `ranking_metrics`

```python
ps.ndcg_at_k(relevance, score, k=10) -> pl.Expr  # Float64, one ranking
ps.ranking_metrics(query, relevance, score, k=10, min_relevance=None,
                   include_no_feedback=False) -> pl.Expr
```

`ranking_metrics` takes long-format data (one row per query and item) and returns
`Struct{n_queries: u32, ndcg, map, mrr, precision, recall, hit_rate}`, averaged over queries.
NDCG@k follows scikit-learn `ndcg_score`, the rest evidently's RecSys metrics. An item is
relevant when `relevance >= min_relevance` (default `> 0`); `include_no_feedback=True` keeps
queries without a relevant item in the averages.

## Accuracy indexes (Harrell, RMS §4.5 and §10.8)

| Function | Returns | R |
|---|---|---|
| `concordance(y, pred, weights=None)` | `Struct{c, dxy, gamma, tau_a, concordant, discordant, tied_x, tied_y, tied_xy, n}` | `survival::concordancefit`, rank statistics of `rms::lrm` |
| `rcorr_cens(time, event, pred)` | `Struct{c, dxy, sd, n, missing, uncensored, relevant_pairs, concordant, uncertain}` | `Hmisc::rcorr.cens` |
| `lrm_stats(y, lp, df, weights=None)` | `Struct{obs, sum_weights, model_lr, df, p_value, c, dxy, gamma, tau_a, r2, r2_n, r2_adj, r2_ess, r2_adj_ess, effective_sample_size, brier, g, gr, gp}` | `print(rms::lrm(...))` stats |
| `val_prob(y, prob)` | `Struct{dxy, c, r2, d, d_chisq, d_p, u, u_chisq, u_p, q, brier, intercept, slope, emax, e90, eavg, s_z, s_p, n}` | `rms::val.prob(p, y, pl = FALSE)` |
| `gini_md(x)` | Float64 | `Hmisc::GiniMd` (the g-index of a linear predictor) |
| `effective_sample_size(freq)` | Float64, `n (1 - Σ P_k³)` from category frequencies | RMS §4.5 |
| `r2_measures(lr, p, n, ess=None)` | elementwise `Struct{r2, r2_adj, r2_ess, r2_adj_ess}` | `Hmisc::R2Measures` |
| `nagelkerke_r2(lr, null_deviance, n)` | elementwise Float64 | `rms::lrm` `R2` |

- `concordance` counts pairs with different `y`, weighted by `w_i w_j`;
  `c = (concordant + tied_x / 2) / (concordant + discordant + tied_x)`.
- `rcorr_cens` expects `pred` where larger means longer survival (pass `-lp` for a Cox linear
  predictor); its pair counts are over ordered pairs, as R reports them.
- `lrm_stats` needs the linear predictor of a binary logistic model with intercept at the
  MLE and the model d.f. (non-intercept coefficients). `r2` is Nagelkerke's R²; `r2_n`,
  `r2_adj`, `r2_ess`, `r2_adj_ess` are `R2(n)`, `R2(p,n)`, `R2(m)`, `R2(p,m)` with `m` the
  effective sample size `3 n₁ n₀ / n`.
- `val_prob` validates probabilities from a model fitted elsewhere: discrimination (`dxy`,
  `c`, `d`), calibration (`intercept`, `slope`, the lowess-curve errors `emax` / `e90` /
  `eavg`, the unreliability test `u`), overall `brier`, `q = d - u`, and Spiegelhalter's
  z test.

```python
# Validate a risk model per hospital
df.group_by("hospital").agg(ps.val_prob("died", "p_hat").alias("v")).unnest("v")
```

## Validation

- **Curves and scores:** pROC ROC curves and AUC, scikit-learn PR / Brier / log-loss /
  calibration definitions recomputed in R, four data sets, to 1e-14 (log-loss 1e-13)
  (`anofox-statistics` `R/data/curves_ts_surv_reference.csv`).
- **AUC null quantiles:** R `qwilcox` for seven class-size pairs to 1e-12
  (`R/data/partial_auc_reference.csv`).
- **Metric suites:** scikit-learn and evidently (binary, multiclass, a class never predicted,
  constant predictions; regression; ranking with ties) and R yardstick, to 1e-12
  (`R/data/metrics_sklearn_reference.csv`, `R/data/monitoring_r_reference.csv`).
- **Accuracy indexes:** `survival::concordancefit`, `Hmisc::somers2` / `rcorr.cens` /
  `R2Measures` / `GiniMd`, `rms::lrm` (unweighted and weighted) and `rms::val.prob`
  (including probabilities of exactly 0 and 1 and constant predictions), to 1e-12 (LR and R²
  1e-9; `val_prob` 1e-8, its p-values 1e-6) (`anofox-regression`
  `tests/fixtures/accuracy_validation.rs`).

The reference files are copied byte-identically into `tests/fixtures/` and pinned by
SHA-256 (`tests/test_evaluation.py`).
