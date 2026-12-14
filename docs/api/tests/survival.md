# Survival Analysis

Non-parametric survival analysis: the Kaplan-Meier estimator and the k-group log-rank test.
New in 0.11.0 (anofox-statistics 0.10 `survival` module). For parametric survival
regression see [Survival Regression (AFT)](../regression/survival.md).

Both functions read a `time` column and an `event` column. `event` is boolean or numeric
1 (event observed) / 0 (right-censored); any other value raises a `ComputeError` when the
expression is evaluated. Rows with a null or non-finite time or a null event are dropped
first (for `log_rank`, rows with a null group too).

> **Validation:** both functions are validated against R `survival::survfit` and
> `survival::survdiff` (survival 3.8) on the upstream reference data (`lung`, a 90-row
> 3-group case with many ties, every conf type at 0.95 and 0.9) and on local references
> (`veteran` with string groups at conf levels 0.99 and 0.8, per-stratum fits, heavy ties,
> a group with zero expected events).

## `kaplan_meier`

Kaplan-Meier survival curve with Greenwood standard errors and pointwise confidence
intervals, matching R's `survfit(Surv(time, event) ~ 1, conf.type = conf_type,
conf.int = conf_level)`.

```python
ps.kaplan_meier(
    time: Union[pl.Expr, str],
    event: Union[pl.Expr, str],          # bool, or 1 = event / 0 = censored
    conf_type: str = "log",              # "log", "log-log" or "plain"
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{time, n_risk, n_event, n_censor, survival, std_err, ci_lower, ci_upper,
n, std_err_log}` — see [Kaplan-Meier Output](../outputs.md#kaplan-meier-output). The curve is
held as parallel list fields, one entry per distinct observed time (event or censoring) in
increasing order, as the rows of an R `survfit` object.

| `conf_type` | Interval | R |
|---|---|---|
| `"log"` (default) | `exp(log S ± z·se)`, upper bound capped at 1 | `conf.type = "log"` |
| `"log-log"` | `S^exp(± z·se / log S)` | `conf.type = "log-log"` |
| `"plain"` | `S ± z·S·se`, clipped to `[0, 1]` | `conf.type = "plain"` |

Here `se` is `std_err_log`, the Greenwood standard error of `log S(t)` (R `fit$std.err`).
`std_err` is the standard error of `S(t)` itself (R `summary(fit)$std.err`). Ties are
handled as in R: subjects censored at an event time are still at risk at that time.

Edge cases follow R: before the first event the interval collapses to `S(t) = 1`
(`"log-log"` gives NaN there, R's `NA`); once `S(t) = 0`, `std_err` and both bounds are NaN
and `std_err_log` is `inf`. No usable rows give empty lists and a null `n`.

**Validation:** R `survfit` on 7 data sets, all three conf types: survival to 1e-14,
standard errors and bounds to 1e-13.

```python
km = df.select(ps.kaplan_meier("time", "status", conf_type="log-log").alias("km")).unnest("km")
# One row per distinct time
curve = km.drop("n").explode(["time", "n_risk", "n_event", "n_censor", "survival",
                              "std_err", "ci_lower", "ci_upper", "std_err_log"])

# One curve per arm
df.group_by("arm").agg(ps.kaplan_meier("time", "status").alias("km"))
```

To get one row per time and arm, unnest and explode the list fields:

```python
(
    df.group_by("arm")
    .agg(ps.kaplan_meier("time", "status").alias("km"))
    .unnest("km")
    .drop("n")
    .explode(["time", "n_risk", "n_event", "n_censor", "survival",
              "std_err", "ci_lower", "ci_upper", "std_err_log"])
)
```

---

## `log_rank`

Log-rank test of equal survival in two or more groups, matching R's
`survdiff(Surv(time, event) ~ group)` (`rho = 0`). Long format: one `time`, one `event` and
one `group` label column.

```python
ps.log_rank(
    time: Union[pl.Expr, str],
    event: Union[pl.Expr, str],          # bool, or 1 = event / 0 = censored
    group: Union[pl.Expr, str],          # cast to String
) -> pl.Expr
```

**Returns:** `Struct{statistic, df, p_value, groups: List[String], n: List[UInt32],
observed: List[Float64], expected: List[Float64]}` — see
[Log-Rank Output](../outputs.md#log-rank-output). `statistic` is the chi-squared statistic
`(O - E)' V⁻ (O - E)`; `df` is the number of groups with a positive expected count minus
one. The per-group values are parallel lists in sorted-label order (R's factor levels), like
the list fields of [`kaplan_meier`](#kaplan_meier).

Group labels are cast to `String`, so numeric labels sort as strings (`"10"` before `"2"`):
zero-pad them if the order matters. A group whose subjects are all censored before the first
event has `expected = 0` and does not count towards `df`, as in R. Fewer than 2 groups, no
rows or a singular variance matrix give NaN statistics and empty lists, never an exception.

**Validation:** R `survdiff` on 9 data sets with 2 to 4 groups: observed / expected to
1e-12, chi-squared and p-value to 1e-10.

```python
lr = df.select(ps.log_rank("time", "status", "arm").alias("lr")).unnest("lr")

# One test per centre
df.group_by("centre").agg(ps.log_rank("time", "status", "arm").alias("lr"))

# One row per group
lr.explode(["groups", "n", "observed", "expected"])
```

---

## Rust API

`kaplan_meier_fit(inputs)` and `log_rank_fit(inputs)` are exported without the `python`
feature. Inputs: `[time, event, conf_type, conf_level]` and `[time, event, group]`
(`event` as Boolean or 0/1 numeric, `group` as String).
