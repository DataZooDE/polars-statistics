# GLS & Mediation Classes

Direct access to generalized least squares and causal mediation analysis outside Polars
expressions. The expression APIs are documented in
[Generalized Least Squares](../regression/gls.md) and
[Causal Mediation Analysis](../regression/mediation.md).

---

## GLS

Generalized least squares for correlated (longitudinal / grouped) data, as R's `nlme::gls`:
`Var(e_g) = sigma^2 A_g R_g A_g` within each group. See the
[structure tables](../regression/gls.md#structures) for every correlation structure and
variance function.

```text
from polars_statistics import GLS

model = GLS(
    correlation="car1",      # "independent", "compound_symmetry", "ar1", "car1",
                             # "exponential", "gaussian", "linear", "spherical",
                             # "unstructured"
    nugget=False,            # spatial structures only
    variance="constant",     # "ident", "power", "exponential"
    method="reml",           # or "ml"
    with_intercept=True,
    confidence_level=0.95,
    max_iter=500,
)
model.fit(x, y, groups, time=None, variance_covariate=None)

model.coefficients, model.std_errors, model.t_values, model.p_values   # N - p d.f.
model.conf_interval_lower, model.conf_interval_upper, model.vcov
model.sigma, model.log_likelihood, model.aic, model.bic, model.n_params, model.df_residual
model.correlation_params, model.variance_params
model.var_cov_intervals()      # intervals(fit, which = "var-cov"), or None
model.fitted_values
model.residuals("normalized")  # "response", "pearson"
model.predict(x_new)
mean, se = model.predict_with_se(x_new)
model.variogram(time=None, type="normalized", nint=20)   # Variogram(fit, form = ~ t | id)
```

- `groups` are integer or string labels; `time` is required by the structures that use a
  distance (default: the position within the group).
- `variance_covariate`: stratum labels for `variance="ident"` (the first row's stratum is the
  reference) or the covariate of `"power"` / `"exponential"`.
- `var_cov_intervals()` returns `correlation` and `variance` (`(m, 3)` arrays of `lower,
  estimate, upper`) and `sigma` (a tuple).
- `variogram` returns `variog`, `dist` and `n_pairs` per distance class; `time` defaults to
  the time given to `fit`.

Validated against R `nlme::gls` on the `anofox-regression` 0.12.2 reference fixtures.

---

## Mediation

Causal mediation analysis for linear models, as R's `mediation::mediate`: ACME (indirect),
ADE (direct), total effect and proportion mediated from the mediator model `M ~ X + C` and the
outcome model `Y ~ X + M + C`.

```text
from polars_statistics import Mediation

med = Mediation(
    method="bootstrap",      # "sobel", "quasi_bayesian"
    boot_ci="percentile",    # or "bca"
    n_sims=1000,
    seed=42,
    confidence_level=0.95,
    treat_value=1.0,
    control_value=0.0,
)
med.fit(y, m, x, covariates=None)   # covariates: (n, k) array

med.acme, med.ade, med.total, med.prop_mediated
med.a, med.b, med.c_prime, med.r_squared_mediator, med.r_squared_outcome
med.n_observations, med.n_sims
med.effects()   # {"acme": {"estimate", "std_error", "statistic", "p_value",
                #           "ci_lower", "ci_upper"}, "ade": ..., "total": ...,
                #  "prop_mediated": ...}
```

Point estimates match `mediation::mediate` exactly; resampling intervals agree within
simulation error (the library's seeded generator).

---

## Class Summary

| Class | Parameters |
|-------|------------|
| `GLS` | `correlation`, `nugget`, `variance`, `method`, `with_intercept`, `confidence_level`, `max_iter` |
| `Mediation` | `method`, `boot_ci`, `n_sims`, `seed`, `confidence_level`, `treat_value`, `control_value` |

---

## See Also

- [Generalized Least Squares](../regression/gls.md) - `gls`, `gls_summary`, `gls_predict`
- [Causal Mediation Analysis](../regression/mediation.md) - `mediate`, `mediate_summary`
- [Linear Model Classes](linear.md)
