# Data Drift

Measures and tests of how far a current sample has moved from a reference sample, for
monitoring features and model inputs. New in 0.14.0. They wrap the `drift` module of
`anofox-statistics` 0.10.1, a port of evidently's `stattests` validated against R
(philentropy, transport, `prop.test`, `chisq.test`) and scipy.

All of them are Polars expressions: use them in `select`, in `group_by().agg()` (one value
per feature, per month, per segment) and with `over`. `drift_report` is a Python helper
that compares two frames column by column.

## Conventions

- **Argument order.** The reference sample comes first, the current sample second.
- **Samples of different lengths.** Two layouts work:
    - *wide*: two columns padded with nulls (nulls are dropped),
      `ps.psi("ref_score", "cur_score")`;
    - *long*: one value column and a boolean mask, `ps.psi("value",
      is_reference=pl.col("period") == "ref")`. Rows where the mask is true are the
      reference, the others the current sample. This is the natural layout after an
      unpivot, so `df.group_by("feature").agg(ps.column_drift("value",
      is_reference="is_ref"))` checks every feature at once.
- **Numbers and labels.** String columns are read as category labels, numeric and boolean
  columns as numbers. Categorical / Enum columns need `categorical=True` (they are cast to
  String; without it the plugin call fails), which also treats integer codes as labels;
  `categorical=False` forces numbers. `drift_report` sets it per column from the schema.
  Label sorts are lexicographic, number sorts numeric.
- **Missing values.** Nulls are dropped, and NaN in numeric samples. Data that leaves a
  measure undefined (an empty sample, an infinite value) gives NaN, empty lists and a null
  decision, never an exception, so one bad group does not fail a `group_by`.
- **Binning** of numeric samples for the divergences (`binning=`):

  | `binning` | Bins |
  |---|---|
  | `"auto"` (default) | evidently's rule: equal-width Sturges bins over the pooled sample when the reference has more than 20 distinct values, one bin per distinct value otherwise |
  | `"sturges"` | `ceil(log2(n) + 1)` equal-width bins over the pooled range (numpy `histogram_bin_edges(pooled, "sturges")`) |
  | `"quantile"` | `n_bins` bins at the reference quantiles (R `quantile` type 7), outer edges open, duplicate edges merged — the credit-scoring PSI convention |
  | `"categorical"` | one bin per distinct pooled value |

- **Zero fill** (`psi`, `kl_divergence`, `zero_fill=`): `"evidently"` replaces zero
  proportions by `1e-4` (or `min_nonzero / 1e6` when the smallest non-zero proportion is
  below `1e-4`); a positive number replaces them by that constant.

## Divergences

The four divergences share one signature and one output,
`Struct{statistic, divergence, n_bins: u32, n_reference: u32, n_current: u32}`.
`divergence` is the Jensen-Shannon divergence for `jensen_shannon` and NaN for the
others. With `proportions=True`, `reference` and `current` are already-binned
proportions of equal length (one row per bin) and the sample sizes are null.

```python
ps.psi(reference, current=None, *, is_reference=None, binning="auto", n_bins=10,
       zero_fill="evidently", categorical=None, proportions=False) -> pl.Expr
ps.kl_divergence(..., zero_fill="evidently", base=None, ...) -> pl.Expr
ps.jensen_shannon(..., base=None, ...) -> pl.Expr
ps.hellinger(...) -> pl.Expr
```

| Function | Statistic | evidently drift rule |
|---|---|---|
| `psi` | `sum((p - q) ln(p / q))` after the zero fill. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate, > 0.25 large shift | `>= 0.1` |
| `kl_divergence` | `KL(p ‖ q) = sum(p log(p / q))` after the zero fill and renormalising; `base=2` gives bits | `>= 0.1` |
| `jensen_shannon` | Jensen-Shannon *distance*, `sqrt(JSD)` (scipy `jensenshannon`); at most `sqrt(ln 2)`, or 1 with `base=2` | `>= 0.1` |
| `hellinger` | `sqrt(1 - sum(sqrt(p q)))`, in [0, 1] | `>= 0.1` |

With `binning="auto"` and more than 20 distinct reference values, `hellinger` counts its
Sturges bins from the number of distinct pooled values (evidently's Hellinger rule);
`"sturges"` uses the pooled sample size as the other measures do.

```python
import polars as pl
import polars_statistics as ps

scores = pl.DataFrame({
    "model": ["m1"] * 8 + ["m2"] * 8,
    "score": [0.1, 0.2, 0.3, 0.4, 0.3, 0.4, 0.5, 0.6] * 2,
    "period": (["ref"] * 4 + ["cur"] * 4) * 2,
})
scores.group_by("model").agg(
    ps.psi("score", is_reference=pl.col("period") == "ref", binning="quantile", n_bins=4)
    .struct.field("statistic")
    .alias("psi")
)
```

### `binned_proportions`

The bins behind the divergences, without zero fill.

```python
ps.binned_proportions(reference, current=None, *, is_reference=None, binning="auto",
                      n_bins=10, categorical=None) -> pl.Expr
```

**Returns:** `Struct{labels: list[str], reference: list[f64], current: list[f64]}`,
parallel lists with one entry per bin. `labels` holds the sorted categories when the bins
are categories (labels, `"categorical"`, or `"auto"` with at most 20 distinct reference
values) and is empty for histogram bins.

## Category drift tests

Numbers are compared as categories (one per distinct value).

### `tvd_test`

Total variation distance `0.5 * sum|p - q|` with a permutation p-value
`(1 + #{TVD* >= TVD}) / (1 + n_permutations)`.

```python
ps.tvd_test(reference, current=None, *, is_reference=None, n_permutations=1000,
            seed=None, categorical=None) -> pl.Expr
```

**Returns:** `Struct{statistic, p_value, n_categories, n_permutations, n_reference,
n_current}`. The p-value is Monte-Carlo; fix `seed` for reproducible output.

### `drift_z_test`

Two-proportion z test of the share of values other than the smallest category (for a 0/1
column, the share of ones). Matches R `prop.test(correct = FALSE)`: the two-sided p-value
is that of `X² = z²`.

```python
ps.drift_z_test(reference, current=None, *, is_reference=None,
                alternative="two-sided", categorical=None) -> pl.Expr
```

**Returns:** `Struct{statistic (z), p_value, estimate_reference, estimate_current,
n_categories, n_reference, n_current}`. One category in both samples gives `z = 0`,
`p = 1`.

### `chisq_drift` / `g_drift`

Goodness of fit of the current category counts against the reference proportions,
`expected = reference counts · n_current / n_reference` (scipy `chisquare` /
`power_divergence`). A category absent from the reference gives an infinite statistic and
`p = 0`.

```python
ps.chisq_drift(reference, current=None, *, is_reference=None, categorical=None) -> pl.Expr
ps.g_drift(reference, current=None, *, is_reference=None, categorical=None) -> pl.Expr
```

**Returns:** `Struct{statistic, df, p_value, categories: list[str], expected: list[f64],
residuals: list[f64]}`, one list entry per sorted category; `residuals` are the Pearson
residuals `(O - E) / sqrt(E)`. For the test of independence of a contingency table see
[`chisq_test`](categorical.md).

## Drift decisions

### `column_drift`

One of evidently's 18 drift tests and its drift decision.

```python
ps.column_drift(reference, current=None, *, is_reference=None, test=None,
                threshold=None, binning="auto", n_bins=10, zero_fill="evidently",
                n_permutations=1000, seed=None, categorical=None) -> pl.Expr
```

**Returns:** `Struct{test: str, score, threshold, drifted: bool}`.

| `test` | Score | Default threshold | Drift when | Labels |
|---|---|---|---|---|
| `"ks"` | Kolmogorov-Smirnov p-value ([`ks_test_2sample`](nonparametric.md)) | 0.05 | `score <= threshold` | |
| `"anderson"` | Anderson-Darling k-sample p-value | 0.1 | `<` | |
| `"cramer_von_mises"` | Cramér-von Mises p-value | 0.1 | `<=` | |
| `"es"` | Epps-Singleton p-value | 0.05 | `<` | |
| `"mannw"` | Mann-Whitney p-value (alternative `less`, as evidently) | 0.05 | `<` | |
| `"t_test"` | Student t-test p-value | 0.05 | `<` | |
| `"empirical_mmd"` | MMD permutation p-value, Gaussian kernel with [`empirical_mmd_bandwidth`](#energy_distance_1d-empirical_mmd_bandwidth) | 0.1 | `<` | |
| `"ed"` | [`energy_distance_1d`](#energy_distance_1d-empirical_mmd_bandwidth) | 0.1 | `>` | |
| `"wasserstein"` | Wasserstein-1 distance / max(SD(reference), 0.001) (the `distance_normed` of [`wasserstein_test`](forecast.md)) | 0.1 | `>=` | |
| `"psi"`, `"kl_div"`, `"jensenshannon"`, `"hellinger"` | the divergences above | 0.1 | `>=` | yes |
| `"chisquare"` | `chisq_drift` p-value | 0.05 | `<` | yes |
| `"g_test"` | `g_drift` p-value | 0.1 | `<` | yes |
| `"z"` | `drift_z_test` p-value | 0.05 | `<` | yes |
| `"fisher_exact"` | Fisher exact p-value (binary columns) | 0.1 | `<` | yes |
| `"TVD"` | `tvd_test` p-value | 0.1 | `<` | yes |

A numeric-only test on a label column raises a `ComputeError`.

**`test=None`** picks the test by evidently's rule and returns its name:

| Column | Reference ≤ 1000 rows | Reference > 1000 rows |
|---|---|---|
| numeric, > 5 distinct pooled values | `ks` | `wasserstein` |
| numeric, 3-5 distinct values | `chisquare` | `jensenshannon` |
| numeric, ≤ 2 distinct values | `z` | `jensenshannon` |
| labels, > 2 categories | `chisquare` | `jensenshannon` |
| labels, ≤ 2 categories | `z` | `jensenshannon` |

```python
long = pl.DataFrame({
    "feature": ["a"] * 8 + ["b"] * 8,
    "value": [1.0, 2, 3, 4, 2, 3, 4, 5] + [1.0, 1, 2, 2, 1, 2, 1, 2],
    "is_ref": [True] * 4 + [False] * 4 + [True] * 4 + [False] * 4,
})
long.group_by("feature").agg(ps.column_drift("value", is_reference="is_ref").alias("d")).unnest("d")
```

### `dataset_drift`

evidently's dataset rule: the dataset drifts when the share of drifted columns is at
least `drift_share`.

```python
ps.dataset_drift(drifted, drift_share=0.5) -> pl.Expr
```

**Returns:** `Struct{n_columns, n_drifted, share_drifted, dataset_drift: bool}`.

### `drift_report`

Runs `column_drift` on every shared column of two frames (String, Categorical and Enum
columns as labels) and returns one row per column.

```python
ps.drift_report(reference, current, columns=None, *, test=None, threshold=None,
                binning="auto", n_bins=10, zero_fill="evidently",
                n_permutations=1000, seed=None) -> pl.DataFrame
```

```python
ref = pl.DataFrame({"x": [1.0, 2, 3, 4, 5, 6], "g": ["a", "b", "a", "b", "a", "b"]})
cur = pl.DataFrame({"x": [4.0, 5, 6, 7, 8], "g": ["a", "a", "a", "a", "b"]})
report = ps.drift_report(ref, cur)          # column, test, score, threshold, drifted
report.select(ps.dataset_drift("drifted").alias("d")).unnest("d")
```

## 1-d helpers

### `energy_distance_1d` / `empirical_mmd_bandwidth`

```python
ps.energy_distance_1d(reference, current=None, *, is_reference=None) -> pl.Expr
ps.empirical_mmd_bandwidth(reference) -> pl.Expr
```

`energy_distance_1d` returns `Struct{distance}`, scipy's `energy_distance`
`sqrt(2E|X−Y| − E|X−X'| − E|Y−Y'|)` (evidently's `ed` score);
[`energy_distance`](forecast.md) is the permutation test on the V-statistic.
`empirical_mmd_bandwidth` returns `Struct{bandwidth}`, `sqrt(median(d²) / 2)` over all
pairwise squared differences of the reference (evidently's `empirical_mmd` kernel).

## Validation

Every function is checked against `drift_reference.csv`, the upstream fixture of
anofox-statistics 0.10.1 copied byte-identically and sha256-pinned (generator
`R/generate_drift_refs.R`): PSI / KL / Hellinger / Jensen-Shannon against philentropy on
evidently's bins (all binnings, both zero fills, both log bases), the z test against
`prop.test`, the goodness-of-fit tests against `chisq.test`, the TVD p-value against a
100 000-permutation Monte-Carlo value, and the `column_drift` scores against R's KS, AD,
CvM, Epps-Singleton, Mann-Whitney, t, energy, MMD and transport results.
