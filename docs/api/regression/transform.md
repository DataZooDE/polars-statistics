# Response Transformations (Box–Cox, Smearing, areg)

Transforming the response and back again (RMS Ch 16). Backed by
`anofox_regression::transform` and validated against `MASS::boxcox`, `Hmisc::smearingEst`
and `Hmisc::areg`.

| Function | R equivalent | Use |
|----------|--------------|-----|
| `ps.box_cox` | `MASS::boxcox(lm(y ~ x))` | Profile likelihood of the power `λ`, with its interval |
| `ps.box_cox_transform` / `ps.box_cox_inverse` | `(y^λ − 1)/λ`, `forecast::InvBoxCox` | Apply a chosen `λ` |
| `ps.smearing_estimate` | `Hmisc::smearingEst` | Mean, median or quantile of `Y` on the original scale from a model of `g(Y)` |
| `ps.areg` / `ps.Areg` | `Hmisc::areg` | Optimal transformations of both sides |

---

## `box_cox`

```text
ps.box_cox(y, *x, lambdas=None, add_intercept=True, conf_level=0.95) -> pl.Expr
```

The profile log-likelihood of `λ` for the linear model of the positive response `y` on `x`
(no `x`: `y ~ 1`). The default grid is MASS's `seq(-2, 2, 0.1)`, and `λ̂` and the
likelihood-ratio interval are searched within the grid's range.

**Returns:** a struct with these fields:

- `lambda` (`λ̂`) and `max_log_likelihood`;
- `ci_lower` / `ci_upper`, NaN when the profile stays above the cut up to the grid's end;
- the grid `lambdas` and its profile `log_likelihood` (MASS's scale);
- `n_observations`.

Rows with a null or non-finite value are dropped.

```python
bc = df.select(ps.box_cox("y", "x1", "x2").alias("bc"))["bc"][0]
bc["lambda"], bc["ci_lower"], bc["ci_upper"]
```

## `box_cox_transform` / `box_cox_inverse`

```text
ps.box_cox_transform(y, lambda_) -> pl.Expr     # (y^λ − 1)/λ, log y at λ = 0
ps.box_cox_inverse(z, lambda_) -> pl.Expr       # (λz + 1)^(1/λ), exp z at λ = 0
```

Both are elementwise. A non-positive `y`, or a `z` with `λz + 1 ≤ 0` (the transform of no
positive `y`), gives NaN.

## `smearing_estimate`

```text
ps.smearing_estimate(lp, residuals, transform="log", *, lambda_=0.0,
                     statistic="mean", q=0.5) -> pl.Expr
```

Duan's smearing estimator for a model of `g(Y)` with linear predictors `lp` and residuals
`r`. The `statistic` chooses the estimate:

| `statistic` | Estimate |
|-------------|----------|
| `mean` | `mean_i g⁻¹(lp + r_i)` (the smearing estimate of `E[Y ∣ x]`) |
| `median` | `g⁻¹(lp + median r)` |
| `quantile` | `g⁻¹(lp + type-7 q-quantile of r)` |
| `fitted` | the naive `g⁻¹(lp)` |

`transform` is `"log"`, `"box_cox"` (with `lambda_`), `"sqrt"` or `"identity"`. Arbitrary
inverse functions are not accepted, because a Python callback can't cross into the Rust
hot loop. All finite residuals of the group are used for every row, and a null `lp` gives
null.

```python
# lp: linear predictors and resid: residuals of a model of log(y)
df.with_columns(ps.smearing_estimate("lp", "resid", "log").alias("mean_y"))
```

## `areg`

```text
ps.areg(y, *x, nk=4, x_types=None, y_type="s") -> pl.Expr
```

Additive regression with optimal transformations of both sides. Each predictor and the
response becomes a restricted cubic spline (`"s"`), stays linear (`"l"`) or is dummy-coded
(`"c"`, all levels but the smallest; categorical predictors as numeric codes). The first
canonical correlation between the bases then gives the transformations that maximise R².
With a linear `y` this is ordinary least squares on the predictor bases. `nk=0` makes every
spline linear.

**Returns:** a struct with these fields:

- `r_squared`;
- `mad` / `med`, the mean and median `|y − ŷ|` on the original scale (NaN when the response
  transformation is not monotone);
- `x_coefficients` and `y_coefficients`, each led by the intercept;
- `y_knots`, plus the basis widths `x_df` and `y_df`;
- `n_observations`.

## `Areg` class

```python
from polars_statistics import Areg

fit = Areg(nk=4, x_types=["s", "s", "c"]).fit(X, y)
fit.r_squared, fit.x_coefficients, fit.y_knots
fit.transformed_y, fit.transformed_x, fit.linear_predictors, fit.residuals
fit.transform_y(y_new)          # the fitted y transformation at new values
fit.predict(X_new)              # linear predictors (transformed-y scale)
fit.inverse_y(fit.predict(X_new))   # back to the y scale (yinv); raises if not monotone
fit.x_bases()                   # [{"type": "s", "knots": [...]}, ...]
fit.bootstrap(n_boot=100, seed=42)  # optimism of R², mean and median |error| (areg(B=))
fit.bootstrap(indices)          # or replay given resamples (0-based row indices)
```
