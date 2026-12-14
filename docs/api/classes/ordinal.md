# Ordinal & Multi-class Classes

Direct access to the ordinal, continuation-ratio and multinomial models outside Polars
expressions. The expression API is documented in
[Ordinal & Multi-class Regression](../regression/ordinal.md).

**Outcomes.** `fit(x, y, ...)` takes `y` as a numeric array (its sorted distinct values are the
levels) or as string labels (sorted lexicographically, or in the order given by
`levels=[...]`, lowest first). For string labels the fitted `levels` are the codes `0..k-1`
and `labels` the strings; `predict` returns values of `levels`.

---

## Ordinal

Cumulative link model, as `rms::orm` / `rms::lrm` / `MASS::polr`:
`P(Y >= y_{j+1} | x) = F(alpha_j + x'beta)` with decreasing `intercepts`. A positive
coefficient shifts the distribution towards higher levels; `MASS::polr`'s thresholds are
`thresholds = -intercepts` with the same coefficients.

```text
from polars_statistics import Ordinal

model = Ordinal(
    link="logistic",         # "probit", "loglog", "cloglog", "cauchit"
    penalty=0.0,             # ridge on the slopes: orm(penalty=)
    max_iter=100,
    tol=1e-10,
    confidence_level=0.95,
)
model.fit(x, y, weights=None, offset=None, levels=None)

model.levels, model.labels, model.counts
model.intercepts, model.thresholds, model.intercept_std_errors
model.coefficients, model.std_errors, model.z_values, model.p_values
model.conf_interval_lower, model.conf_interval_upper
model.vcov                     # (k - 1 + p) square, intercepts first
model.vcov_slopes, model.vcov_sandwich()    # sandwich: var.penalty = "sandwich"
model.log_likelihood, model.null_log_likelihood, model.penalized_log_likelihood
model.lr_chisq, model.lr_df, model.effective_df, model.lr_p_value, model.aic

model.cluster_vcov(cluster_ids)            # rms::robcov(fit, cluster); type="hc1", ...
model.score_contributions()                # (n, k - 1 + p)
model.proportional_odds_test(columns=None) # score test of parallel slopes
Ordinal.xmean_ordinaly(x_col, y, cr=True)  # rms::plot.xmean.ordinaly numbers

model.predict_proba(x_new)       # P(Y = y_j | x), (n, k)
model.predict_exceedance(x_new)  # P(Y >= y_{j+1} | x), (n, k - 1)
model.predict(x_new)             # most probable level
model.predict_linear(x_new)      # x'beta
model.predict_mean(x_new)        # rms::Mean.orm
mean, se = model.predict_mean_with_se(x_new)
model.predict_quantile(x_new, q=0.5, method="interpolated")   # rms::Quantile.orm
model.predict_quantile_ci(x_new, q=0.9, method="discrete")    # dict: estimate, lower, upper
```

- `cluster_vcov(clusters, type="robcov", cadjust=True)` uses the fitted rows; `type="robcov"`
  is `rms::robcov` exactly, `"hc0"`–`"hc3"` the generic cluster sandwich. A 2-D `clusters`
  array gives multi-way clustering.
- `proportional_odds_test(columns)` returns `statistic`, `df` (`len(columns) * (k - 2)`) and
  `p_value`; it is dense in `k`, so meant for a modest number of categories.
- `xmean_ordinaly` (a static method) returns `levels`, `observed`, `expected_po` and
  `expected_cr` (`None` with `cr=False`).

Validated against R `rms::orm` / `lrm` / `robcov` / `Mean.orm` / `Quantile.orm` and
`MASS::polr` on the `anofox-regression` 0.12.2 reference fixtures.

---

## ContinuationRatio

Continuation-ratio ordinal model (RMS §13.4), as `lrm` on `rms::cr.setup` data:
`logit P(Y = y_j | Y >= y_j, x) = theta_j + x'gamma`, optionally with cohort-specific slopes.

```text
from polars_statistics import ContinuationRatio

model = ContinuationRatio(cohort_specific=None, confidence_level=0.95)
model.fit(x, y, weights=None, levels=None)      # at least three levels

model.terms          # "Intercept", "cohort=y>=2", ..., "x1", ..., "x1:cohort=y>=2", ...
model.coefficients, model.std_errors, model.z_values, model.p_values, model.vcov
model.conf_interval_lower, model.conf_interval_upper
model.log_likelihood, model.aic

model.predict_conditional(x_new)   # P(Y = y_j | Y >= y_j, x), (n, k - 1)
model.predict_proba(x_new)         # P(Y = y_j | x), (n, k)
model.predict(x_new)
ContinuationRatio.cr_setup(y)      # rms::cr.setup: y, cohort, subs, reps, levels
```

Validated against `rms::cr.setup` + `lrm` / `glm` on the `anofox-regression` 0.12.2 reference
fixtures.

---

## MultinomialLogistic

Multinomial (softmax) logistic regression with sklearn's elastic-net objective; `C=inf` is the
unpenalized fit of `nnet::multinom`. Two classes give one coefficient row (the log-odds of the
second class), `K >= 3` classes one row per class, centred to sum to zero.

```text
from polars_statistics import MultinomialLogistic

model = MultinomialLogistic(C=1.0, l1_ratio=0.0, with_intercept=True, max_iter=100, tol=1e-8)
model.fit(x, y, weights=None, levels=None)

model.classes, model.labels                 # sklearn classes_ (codes for string labels)
model.coefficients, model.intercepts        # coef_ (rows x p), intercept_
model.log_likelihood, model.objective, model.converged, model.iterations

model.predict_proba(x_new)                  # (n, K), columns in classes order
model.decision_function(x_new)
model.predict(x_new)
model.score(x_new, y_new)                   # accuracy; labels encoded as in fit
```

No standard errors (the penalized fit reports none). The unpenalized fit is validated against
`nnet::multinom` (`tests/fixtures/multinomial_v012_reference.R`).

---

## Class Summary

| Class | Parameters |
|-------|------------|
| `Ordinal` | `link`, `penalty`, `max_iter`, `tol`, `confidence_level` |
| `ContinuationRatio` | `cohort_specific`, `confidence_level` |
| `MultinomialLogistic` | `C`, `l1_ratio`, `with_intercept`, `max_iter`, `tol` |

---

## See Also

- [Ordinal & Multi-class Regression](../regression/ordinal.md) - Expression API
- [GLM Model Classes](glm.md) - binary `Logistic` / `LogisticRegression`
