# Parametric Tests

Parametric statistical tests that assume specific distributional properties of the data. These tests are generally more powerful than non-parametric alternatives when their assumptions are met.

> **Validation:** All tests are validated against R implementations in the anofox-statistics crate.

## `one_way_anova`

One-way ANOVA for comparing means across two or more independent groups.

Supports two variants: **Fisher's ANOVA** (classic F-test, assumes equal variances) and
**Welch's ANOVA** (does not assume equal variances). Use `df.select(ps.one_way_anova(...))` on
the full DataFrame — pass each group as its own column, not as a long-format column.

```python
ps.one_way_anova(
    *groups: Union[pl.Expr, str],   # Two or more column expressions or names
    kind: str = "fisher",           # "fisher" (default) or "welch"
) -> pl.Expr
```

**Returns:**
`Struct{statistic: Float64, df_between: Float64, df_within: Float64, p_value: Float64,
ss_between: Float64, ss_within: Float64, ms_between: Float64, ms_within: Float64,
eta_squared: Float64, n_groups: UInt32}`

> **Note:** When `kind="welch"`, the fields `ss_between`, `ss_within`, `ms_between`,
> `ms_within`, and `eta_squared` are `NaN` — Welch's method does not decompose sums of squares.

**Assumptions:**
- Independent observations within and between groups
- For Fisher variant: equal variances (homoscedasticity)
- Data approximately normally distributed per group

**When to use:**
- Comparing means across three or more groups in one step
- Use `kind="welch"` when group variances differ (heteroscedasticity)
- Check variance equality first with [`brown_forsythe`](#brown_forsythe)
- If significant, follow up with [`tukey_hsd` or `pairwise_t_test`](posthoc.md) to find which pairs of groups differ

**Example:**
```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "control":     [1.0, 2.0, 3.0],
    "treatment_a": [4.0, 5.0, 6.0],
    "treatment_b": [7.0, 8.0, 9.0],
})

# Fisher ANOVA (assumes equal variances)
df.select(ps.one_way_anova("control", "treatment_a", "treatment_b"))

# Welch ANOVA (does not assume equal variances)
df.select(ps.one_way_anova("control", "treatment_a", "treatment_b", kind="welch"))
```

---

## `two_way_anova`

Two-way ANOVA for testing main effects of two factors and their interaction.

Partitions the total variance into contributions from factor A, factor B, the A×B
interaction, and within-group error. Pass data as columns of equal length — one column
per cell in the A×B design (or use a long-format column with group columns).

```python
ps.two_way_anova(
    *groups: Union[pl.Expr, str],   # Data columns for each cell (A_levels × B_levels)
    n_levels_a: int,                 # Number of levels for factor A
    n_levels_b: int,                 # Number of levels for factor B
    kind: str = "fisher",            # "fisher" (default; assumes equal variances)
) -> pl.Expr
```

**Returns:**
`Struct{f_a: Float64, p_a: Float64, f_b: Float64, p_b: Float64,
f_ab: Float64, p_ab: Float64, df_a: Float64, df_b: Float64, df_ab: Float64,
df_within: Float64, ss_a: Float64, ss_b: Float64, ss_ab: Float64, ss_within: Float64}`

**Assumptions:**
- Independent observations within each cell
- Equal variances across cells (Fisher variant)
- Data approximately normally distributed per cell
- Balanced or near-balanced design recommended

**When to use:**
- Testing whether two categorical factors each influence a continuous outcome
- Testing whether the effect of factor A differs across levels of factor B (interaction)
- Use `one_way_anova` when only one grouping factor is present

**Example:**
```python
import polars as pl
import polars_statistics as ps

# 2×2 design: 2 treatments × 2 time points, 4 observations per cell
df = pl.DataFrame({
    "treat_a_time_1": [1.0, 2.0, 1.5, 2.5],
    "treat_a_time_2": [3.0, 4.0, 3.5, 4.5],
    "treat_b_time_1": [2.0, 3.0, 2.5, 3.5],
    "treat_b_time_2": [5.0, 6.0, 5.5, 6.5],
})

result = df.select(
    ps.two_way_anova(
        "treat_a_time_1", "treat_a_time_2",
        "treat_b_time_1", "treat_b_time_2",
        n_levels_a=2, n_levels_b=2
    ).alias("anova")
)
```

---

## `repeated_measures_anova`

Repeated-measures ANOVA with Mauchly's sphericity test and epsilon corrections.

Extends one-way ANOVA to within-subject designs where each participant is measured
under all conditions. Automatically applies Greenhouse-Geisser (ε) and Huynh-Feldt
(ε̃) corrections when sphericity is violated.

```python
ps.repeated_measures_anova(
    *conditions: Union[pl.Expr, str],  # One column per repeated condition
) -> pl.Expr
```

**Returns:**
`Struct{f_statistic: Float64, p_value: Float64, df_between: Float64, df_error: Float64,
ss_between: Float64, ss_error: Float64, mauchly_w: Float64, mauchly_p: Float64,
epsilon_gg: Float64, epsilon_hf: Float64, p_gg: Float64, p_hf: Float64,
eta_squared: Float64, n_subjects: UInt32}`

**Assumptions:**
- Same subjects measured across all conditions (within-subject design)
- Sphericity (equality of variances of pairwise differences) — tested automatically via Mauchly's test
- Use ε-corrected p-values (`p_gg` or `p_hf`) when `mauchly_p < 0.05`

**When to use:**
- Before/after measurements with more than two time points
- Crossover experiments where subjects receive all treatments
- Preference: use `p_gg` for conservative correction; `p_hf` when the Huynh-Feldt estimate is close to 1

**Example:**
```python
import polars as pl
import polars_statistics as ps

# 10 subjects measured at 3 time points
df = pl.DataFrame({
    "time1": [4.0, 5.0, 3.0, 6.0, 4.5, 5.5, 3.5, 6.5, 4.0, 5.0],
    "time2": [5.0, 6.0, 4.0, 7.0, 5.5, 6.5, 4.5, 7.5, 5.0, 6.0],
    "time3": [6.0, 7.0, 5.0, 8.0, 6.5, 7.5, 5.5, 8.5, 6.0, 7.0],
})

result = df.select(
    ps.repeated_measures_anova("time1", "time2", "time3").alias("rm_anova")
)
# Use result["rm_anova"]["p_gg"] for Greenhouse-Geisser corrected p-value
```

---

## `ttest_ind`

Independent samples t-test for comparing means of two groups.

**Welch's t-test** (default, `equal_var=False`) does not assume equal variances and is generally recommended. **Student's t-test** (`equal_var=True`) assumes equal variances and has slightly more power when the assumption holds.

```python
ps.ttest_ind(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
    equal_var: bool = False,         # False = Welch's, True = Student's
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Assumptions:**
- Independent observations within and between groups
- Data approximately normally distributed (robust to violations with n > 30)
- For Student's t: equal variances (homoscedasticity)

**Interpretation:**
- `p_value < alpha`: Reject null hypothesis of equal means
- `alternative="less"`: Test if mean(x) < mean(y)
- `alternative="greater"`: Test if mean(x) > mean(y)

**Example:**
```python
# Compare treatment vs control group means
df.select(ps.ttest_ind("treatment", "control", alternative="two-sided"))

# Per-group comparison
df.group_by("experiment").agg(
    ps.ttest_ind("treatment", "control").alias("test")
)
```

---

## `ttest_paired`

Paired samples t-test for comparing means of two related measurements.

Tests whether the mean difference between paired observations differs from zero. More powerful than independent t-test when observations are naturally paired (e.g., before/after measurements on the same subjects).

```python
ps.ttest_paired(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Assumptions:**
- Paired observations (same subjects measured twice)
- Differences approximately normally distributed
- Independence between pairs

**When to use:**
- Before/after measurements on the same subjects
- Matched pairs design
- Repeated measures with two time points

**Example:**
```python
# Test if treatment changed scores
df.select(ps.ttest_paired("before", "after"))

# Directional test: did scores increase?
df.select(ps.ttest_paired("before", "after", alternative="less"))
```

---

## `ttest_1samp`

One-sample t-test of whether the mean of `x` equals `mu`, with the confidence interval for
the mean and Cohen's d. New in 0.10.0 (upstream `t_test_one_sample` + `cohens_d_one_sample`).

```python
ps.ttest_1samp(
    x: Union[pl.Expr, str],
    mu: float = 0.0,
    alternative: str = "two-sided",  # "two-sided", "less", "greater"
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, df: Float64, p_value: Float64, estimate: Float64, ci_lower: Float64, ci_upper: Float64, cohens_d: Float64}`

- `estimate`: the sample mean; `ci_lower`/`ci_upper`: the `conf_level` interval for the mean
  (one-sided alternatives give an infinite bound)
- `cohens_d`: `(mean(x) - mu) / sd(x)`, as [`cohens_d_one_sample`](effect-sizes.md#cohens_d_one_sample)

**R equivalent:** `t.test(x, mu = mu, alternative = alternative, conf.level = conf_level)`.
Validated against R for all three alternatives at 0.95 and 0.9 (statistic and df 1e-10,
p-value and interval 1e-9).

**Notes:** Non-finite values are dropped; fewer than 2 observations give an all-NaN struct.
`ValueError` for a `conf_level` outside `(0, 1)`.

**Example:**
```python
# Is the mean response time 5 seconds?
df.select(ps.ttest_1samp("response_time", mu=5.0).alias("t")).unnest("t")

# One-sided, per group
df.group_by("site").agg(ps.ttest_1samp("y", mu=0.0, alternative="greater").alias("t"))
```

---

## `brown_forsythe`

Brown-Forsythe test for equality of variances (homoscedasticity).

A robust alternative to Levene's test that uses deviations from group medians instead of means. Recommended for checking variance homogeneity before using tests that assume equal variances.

```python
ps.brown_forsythe(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Interpretation:**
- `p_value > 0.05`: Variances can be considered equal
- `p_value < 0.05`: Evidence of unequal variances (heteroscedasticity)

**When to use:**
- Before ANOVA or Student's t-test to verify equal variance assumption
- When comparing spread of two distributions
- More robust than Levene's test for non-normal data

**Example:**
```python
# Check if variances are equal before using equal_var=True
variance_test = df.select(ps.brown_forsythe("group1", "group2"))
```

---

## `yuen_test`

Yuen's test for trimmed means—a robust alternative to the independent t-test.

Compares trimmed means of two groups, reducing the influence of outliers. The test trims a proportion of observations from each tail before computing means and standard errors.

```python
ps.yuen_test(
    x: Union[pl.Expr, str],
    y: Union[pl.Expr, str],
    trim: float = 0.2,  # Proportion to trim from each tail
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64}`

**Parameters:**
- `trim=0.2` (default): Removes 20% from each tail, using the middle 60% of data
- `trim=0.1`: Removes 10% from each tail, using the middle 80%
- `trim=0.0`: Equivalent to Student's t-test

**When to use:**
- Data contains outliers or heavy tails
- Distribution is skewed
- You want robust inference without removing outliers manually

**Note:** The trimmed mean with 20% trimming is approximately 95% as efficient as the mean for normal data, but much more robust to contamination.

**Example:**
```python
# Robust comparison with default 20% trimming
df.select(ps.yuen_test("treatment", "control"))

# Less trimming for cleaner data
df.select(ps.yuen_test("treatment", "control", trim=0.1))
```

---

## Choosing a Test

| Situation | Recommended Test |
|-----------|-----------------|
| Two independent groups, normal data | `ttest_ind` (Welch's) |
| Two independent groups, outliers present | `yuen_test` |
| Paired/repeated measurements | `ttest_paired` |
| Check variance equality | `brown_forsythe` |
| Three or more independent groups | `one_way_anova` |
| Two independent factors (main effects + interaction) | `two_way_anova` |
| Same subjects measured across conditions | `repeated_measures_anova` |
| Non-normal data | Consider [Non-Parametric Tests](nonparametric.md) |

---

## See Also

- [Non-Parametric Tests](nonparametric.md) - Distribution-free alternatives (Mann-Whitney, Wilcoxon)
- [Post-hoc Tests & Multiple Comparisons](posthoc.md) - `tukey_hsd`, `pairwise_t_test` (pairwise follow-up after `one_way_anova`)
- [TOST Equivalence Tests](tost.md) - Test for practical equivalence rather than difference
- [Distributional Tests](distributional.md) - Test normality assumptions
