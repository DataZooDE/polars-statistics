# Validation, Calibration & bootcov

rms-style resampling checks of a model: how optimistic its apparent performance is
(`validate`), how well its predictions are calibrated (`calibrate`, `calibrate.cph`), and a
bootstrap covariance of its coefficients (`bootcov`). New in 0.15.0. They wrap
`anofox-regression` 0.12.2 (`validation`) and are validated against rms 8.1.1 on the upstream
fixtures, which replay R's resamples exactly.

Each expression refits the model (OLS or logistic, with the formula's terms) on every
resample of the complete cases, per group. Spline knots stay at their full-data values, as in
rms.

**Resampling** (shared by all four):

| Parameter | Meaning |
|-----------|---------|
| `method` | `"boot"` (Efron's optimism bootstrap, default), `"crossvalidation"` (`B` folds) or `".632"` |
| `B` | number of resamples or folds |
| `seed` | seed of the draws (a SplitMix64 generator, so draws differ from R's) |
| `indices` | explicit samples: a list of lists of 0-based complete-case rows (replays R's draws) |
| `perm` | explicit row permutation for cross-validation |

---

## `rms_validate`

```text
ps.rms_validate(formula, *, model="ols", method="boot", B=40, seed=1, indices=None,
                perm=None) -> pl.Expr
```

Parallel lists over the performance indexes — logistic: `Dxy`, `R2`, `Intercept`, `Slope`,
`Emax`, `D`, `U`, `Q`, `B`, `g`, `gp`; OLS: `R-square`, `MSE`, `g`, `Intercept`, `Slope` —
with `original`, `training`, `test`, `optimism` (`training − test`), `corrected`
(`original − optimism`) and `n` (successful resamples), plus `failed` and `n_observations`.

```python
v = df.select(ps.rms_validate("y ~ rcs(age, 4) + sex", model="logistic", B=200).alias("v"))
v.select(pl.col("v").struct.field("index", "original", "optimism", "corrected")).explode(pl.all())
```

## `rms_calibrate`

```text
ps.rms_calibrate(formula, *, model="ols", predy=None, method="boot", B=40, seed=1,
                 indices=None, perm=None) -> pl.Expr
```

The apparent calibration curve and its optimism-corrected version at `predy` (default: rms's
grid over the predictions): parallel lists `predy`, `calibrated_orig`,
`calibrated_corrected`, `optimism`, `n`; scalars `mean_abs_error`, `mean_squared_error`,
`quantile90_abs_error` of the corrected curve.

## `rms_calibrate_cph`

```text
ps.rms_calibrate_cph(time, event, formula, *, u, m=50, cuts=None, method="boot", B=40,
                     seed=1, indices=None, perm=None, eps=1e-4, max_iter=10) -> pl.Expr
```

Calibration of a Cox model's predicted survival at time `u` (`calibrate.cph`,
`cmethod = "KM"`). The observations are grouped by predicted survival (`m` per group, or by
`cuts`). For each group it returns `mean_predicted`, its Kaplan–Meier estimate `km`,
`km_corrected`, `std_err`, and the bootstrap table of `KM − predicted`: `index_orig`,
`training`, `test`, `optimism`, `corrected`, `n`. Also `cuts`. The formula holds only the
predictors (`"~ age + sex"`). The Cox fits use rms `cph`'s convergence settings by default.

## `rms_bootcov`

```text
ps.rms_bootcov(formula, *, model="ols", B=200, seed=1, indices=None, cluster=None,
               level=0.95) -> pl.Expr
```

Refits on `B` bootstrap samples of the rows, or of whole clusters with `cluster=`, and
returns `coefficients` (full-data fit), `boot_mean`, `se`, percentile `lower` / `upper`
(intercept first, design order), `vcov` (a list of rows, divisor `B − 1`), `failed` and
`n_observations`. Feed `vcov` to [`wald_anova_from_fit`](rms-anova.md#wald_anova_from_fit) for
bootstrap Wald tests.

## Notes

- `validate` / `calibrate` refit the same model on each resample. They do not replay a
  modelling process such as `fastbw` selection or penalization (rms's `bw = TRUE`).
- Not yet available: `validate.cph` and validation of other GLM families or ordinal models.
