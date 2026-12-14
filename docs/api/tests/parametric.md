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
eta_squared: Float64, n_groups: UInt32, group_sizes: List(UInt32), group_means: List(Float64),
grand_mean: Float64, ss_total: Float64}`

`group_sizes` and `group_means` have one entry per group, in argument order. `grand_mean` is the
mean of all observations and `ss_total` the total sum of squares (`ss_between + ss_within`).
The last four fields were added in 0.11.0. On error (e.g. fewer than 2 groups) the scalars are
`NaN`, `n_groups` is 0 and the lists are empty.

> **Note:** When `kind="welch"`, the fields `ss_between`, `ss_within`, `ms_between`,
> `ms_within`, `eta_squared`, `grand_mean` and `ss_total` are `NaN` — Welch's method does not
> decompose sums of squares. `group_sizes` and `group_means` are filled for both kinds.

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
interaction, and within-cell error, with Type III sums of squares (R
`car::Anova(type = "III")` with sum-to-zero contrasts). Data are in long format: one value
column and two factor columns (strings or integers, encoded automatically). Every A×B cell
must contain at least one observation.

```python
ps.two_way_anova(
    value: Union[pl.Expr, str],     # Dependent variable
    factor_a: Union[pl.Expr, str],  # Factor A labels
    factor_b: Union[pl.Expr, str],  # Factor B labels
) -> pl.Expr
```

**Returns:**
`Struct{a_ss, a_df, a_ms, a_f, a_p_value, b_ss, b_df, b_ms, b_f, b_p_value,
ab_ss, ab_df, ab_ms, ab_f, ab_p_value, residual_ss, residual_df, residual_ms,
grand_mean: Float64, n: UInt32, levels_a: UInt32, levels_b: UInt32,
total_ss: Float64, total_df: Float64, total_ms: Float64,
cell_means: List(List(Float64)), marginal_means_a: List(Float64), marginal_means_b: List(Float64)}`
(fields without a type are Float64).

- `levels_a` / `levels_b`: number of levels of each factor.
- `total_ss`, `total_df`, `total_ms`: the total row (`sum((y - grand_mean)^2)`, `n - 1`).
- `cell_means[i][j]`: mean of the cell with the i-th level of A and the j-th level of B.
- `marginal_means_a[i]` / `marginal_means_b[j]`: mean of all observations at that level.

Levels are indexed in sorted-label order. The fields from `levels_a` on were added in 0.11.0.
On error the scalars are `NaN`, the counts 0 and the lists empty.

**Assumptions:**
- Independent observations within each cell
- Equal variances across cells
- Data approximately normally distributed per cell

**When to use:**
- Testing whether two categorical factors each influence a continuous outcome
- Testing whether the effect of factor A differs across levels of factor B (interaction)
- Use `one_way_anova` when only one grouping factor is present

**Example:**
```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "score": [1.0, 2.0, 1.5, 3.0, 4.0, 3.5, 2.0, 3.0, 2.5, 5.0, 6.0, 5.5],
    "treatment": ["a"] * 6 + ["b"] * 6,
    "time": ["t1", "t1", "t1", "t2", "t2", "t2"] * 2,
})

res = df.select(ps.two_way_anova("score", "treatment", "time").alias("anova")).unnest("anova")
res["cell_means"][0].to_list()  # [[1.5, 3.5], [2.5, 5.5]] — rows: treatment a, b; cols: t1, t2
```

---

## `repeated_measures_anova`

Repeated-measures ANOVA with Mauchly's sphericity test and epsilon corrections.

Extends one-way ANOVA to within-subject designs where each participant is measured
under all conditions. Reports Greenhouse-Geisser and Huynh-Feldt corrected p-values
(k ≥ 3 conditions). Data are in long format; the design must be balanced.

```python
ps.repeated_measures_anova(
    value: Union[pl.Expr, str],      # Observed value
    subject: Union[pl.Expr, str],    # Subject identifier
    condition: Union[pl.Expr, str],  # Condition / time point
    compute_sphericity: bool = True,
) -> pl.Expr
```

**Returns:**
`Struct{ws_f, ws_df, ws_ss, ws_ms, ws_p_value, error_df, error_ss, error_ms,
mauchly_w, mauchly_p_value, gg_epsilon, gg_p_value, hf_epsilon, hf_p_value, grand_mean,
subjects_ss, subjects_df, subjects_ms, mauchly_chi_square, mauchly_df,
gg_df_num, gg_df_den, hf_df_num, hf_df_den,
condition_means: List(Float64), subject_means: List(Float64)}` (fields without a type are
Float64).

- `ws_*`: within-subjects (condition) effect; `error_*`: subject × condition error term.
- `subjects_ss`, `subjects_df`, `subjects_ms`: the between-subjects row.
- `mauchly_chi_square`, `mauchly_df`: chi-square approximation of Mauchly's test
  (`-(n - 1) rho log W`, as `stats::mauchly.test`).
- `gg_df_num`, `gg_df_den`, `hf_df_num`, `hf_df_den`: epsilon-corrected degrees of freedom.
  `hf_epsilon` is Lecoutre's corrected Huynh-Feldt estimate capped at 1 (R `afex`/`car`).
- `condition_means`, `subject_means`: in sorted-label order of `condition` / `subject`.

Sphericity and correction fields are `NaN` for k < 3 or `compute_sphericity=False`. The
fields from `subjects_ss` on were added in 0.11.0. An unbalanced design gives `NaN` scalars and
empty lists.

**Assumptions:**
- Same subjects measured across all conditions (within-subject design)
- Sphericity (equality of variances of pairwise differences) — tested via Mauchly's test
- Use the ε-corrected p-values (`gg_p_value` or `hf_p_value`) when `mauchly_p_value < 0.05`

**When to use:**
- Before/after measurements with more than two time points
- Crossover experiments where subjects receive all treatments

**Example:**
```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "subject": [s for s in range(5) for _ in range(3)],
    "time": ["t1", "t2", "t3"] * 5,
    "score": [4.0, 5.2, 6.1, 5.0, 5.9, 7.3, 3.0, 4.4, 4.9, 6.0, 7.1, 8.2, 4.5, 5.1, 6.6],
})

res = df.select(
    ps.repeated_measures_anova("score", "subject", "time").alias("rm")
).unnest("rm")
res.select("ws_f", "gg_p_value", "gg_df_num", "gg_df_den", "condition_means")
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
    mu: float = 0.0,                 # Null value of mean(x) - mean(y)
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, mean_x: Float64,
mean_y: Float64, ci_lower: Float64, ci_upper: Float64}`

`df` is the Welch-Satterthwaite (or pooled) degrees of freedom, `mean_x`/`mean_y` the sample
means and `ci_lower`/`ci_upper` the `conf_level` interval for `mean(x) - mean(y)`, as R
`t.test` (one-sided alternatives give an infinite bound). The fields after `p_value` were added
in 0.11.0; all fields are `NaN` on error.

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
    mu: float = 0.0,                 # Null value of the mean difference
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, mean_x: Float64,
mean_y: Float64, ci_lower: Float64, ci_upper: Float64}`

As in the `TTestPaired` class, `mean_x` is the mean difference `mean(x - y)` and `mean_y` is
`NaN`; `ci_lower`/`ci_upper` bound the mean difference (R `t.test(paired = TRUE)`). The fields
after `p_value` were added in 0.11.0.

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

**Returns:** `Struct{statistic: Float64, p_value: Float64, df1: Float64, df2: Float64}`

`statistic` is the F statistic of R `car::leveneTest(center = median)` with degrees of freedom
`df1 = k - 1` and `df2 = N - k` (`df1`/`df2` added in 0.11.0, also on the `BrownForsythe`
class).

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
    alternative: str = "two-sided",
    conf_level: float = 0.95,
) -> pl.Expr
```

**Returns:** `Struct{statistic: Float64, p_value: Float64, df: Float64, diff: Float64,
trimmed_mean_x: Float64, trimmed_mean_y: Float64, ci_lower: Float64, ci_upper: Float64}`

As R `WRS2::yuen` and the `YuenTest` class: `diff = trimmed_mean_x - trimmed_mean_y`, `df` is
the Welch-Satterthwaite degrees of freedom and `ci_lower`/`ci_upper` the two-sided
`conf_level` interval for `diff` (whatever the `alternative`). The fields after `p_value` were
added in 0.11.0.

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
