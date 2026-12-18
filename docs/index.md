# polars-statistics

High-performance statistical testing and regression for [Polars](https://pola.rs/) DataFrames, powered by Rust.

---

## Features

- **Native Polars Expressions** — Full support for `group_by`, `over`, and lazy evaluation
- **Statistical Tests** — Parametric, non-parametric, distributional (incl. Wasserstein and MMD), correlation, categorical, time-series (ACF/PACF, Ljung-Box, Durbin-Watson), survival (Kaplan–Meier, log-rank), forecast comparison, and TOST equivalence tests
- **Model Evaluation** — ROC / PR / calibration curves, AUC, Brier and log-loss, classification / regression / ranking metric suites, and Harrell's accuracy indexes (concordance, `lrm_stats`, `val_prob`)
- **Data Drift** — PSI, Kullback-Leibler, Jensen-Shannon and Hellinger divergences, category drift tests, and evidently's per-column and dataset drift decisions
- **Model Monitoring** — isotonic and Platt calibration, PCA, NannyML's reconstruction drift, threshold bands and CBPE performance estimation against a fitted reference, and embedding drift
- **Regression Models** — OLS, Ridge, Elastic Net, WLS, Quantile, Isotonic, GLMs, ALM (24+ distributions), survival (Cox PH, AFT), ordinal (proportional odds / `orm`, continuation ratio), multinomial logistic, GLS for longitudinal data, and causal mediation analysis
- **Formula Syntax** — R-style formulas with polynomial, interaction and regression-spline terms (`rcs`, `lsp`, `bs`)
- **Inference & Diagnostics** — Prediction standard errors, robust and cluster covariance, nested F-tests and ANOVA tables, Breusch-Pagan / White tests, condition number, exact separation detection, leave-one-out / PRESS
- **High Performance** — Rust-powered with zero-copy data transfer and automatic parallelization

## What's New in 0.15.0

The rms toolkit, phase 2, on the formula's terms (splines, `cat()`, spline interactions and
`%ia%`):

- **Term tests:** `wald_anova` (`anova.rms` chunk tests) and `fastbw` backward step-down.
- **Effects:** `rms_summary` (inter-quartile effects and odds ratios), `rms_contrast`,
  `rms_predict` curves with simultaneous bands, and `rms_nomogram`.
- **Penalized models:** `rms_penalized` (`ols` / `lrm` with `penalty =`) and `pentrace`.
- **Validation:** `rms_validate`, `rms_calibrate`, `rms_calibrate_cph` and `rms_bootcov`.

The release is additive apart from one fix in formula parsing — see
[Upgrading from 0.14 to 0.15](migration.md#upgrading-from-014-to-015) and the
[New in 0.15.0](API_REFERENCE.md#new-in-0150) index.

## What's New in 0.14.0

- **Model evaluation:** ROC / PR / calibration curves, AUC with its random-classifier
  p-value, Brier and log-loss, classification / regression / ranking metric suites, and
  Harrell's `concordance`, `rcorr_cens`, `lrm_stats` and `val_prob`.
- **Four model families:** ordinal regression (`Ordinal` as `rms::orm` / `MASS::polr`,
  `ContinuationRatio`), multinomial logistic regression, generalized least squares for
  longitudinal data (`GLS`, as `nlme::gls`) and causal mediation analysis (`Mediation`, as
  `mediation::mediate`).
- **Data drift:** PSI, Kullback-Leibler, Jensen-Shannon and Hellinger divergences,
  category drift tests, and evidently's per-column and dataset drift decisions.
- **Model monitoring:** isotonic and Platt calibrators, PCA and NannyML's reconstruction
  drift, threshold bands, CBPE performance estimation without labels, and embedding drift.
- **Splines and transformations:** `rms`-style restricted cubic and linear splines and
  B-splines, also as formula terms, the `Terms` structure for per-term tests, Box–Cox,
  smearing back-transformation and `Hmisc::areg`.

0.12.0 and 0.13.0 were not published; their work ships in 0.14.0. The release is
additive — see [Upgrading from 0.11 to 0.14](migration.md#upgrading-from-011-to-014) and
the [New in 0.14.0](API_REFERENCE.md#new-in-0140) index.

## What's New in 0.11.0

Survival analysis (Kaplan–Meier, log-rank, Cox proportional hazards, AFT survival curves),
Wasserstein and multivariate MMD tests, GLM likelihood inference (LR, score and Wald tests,
profile CIs, cluster-robust covariance), quantile regression inference, `na_action=`, and
new fields on many test outputs. One output changed meaning: the categorical association
measures now report the z statistic in `statistic` and the SE in `se` — see
[Upgrading from 0.10 to 0.11](migration.md#upgrading-from-010-to-011) and the
[New in 0.11.0](API_REFERENCE.md#new-in-0110) index.

## What's New in 0.10.0

New tests (`ttest_1samp`, two-/k-sample distribution tests, time-series diagnostics),
block bootstraps, prediction standard errors, robust covariance, model comparison and
heteroskedasticity tests, plus new model options. Some outputs and defaults changed —
see [Upgrading from 0.9 to 0.10](migration.md#upgrading-from-09-to-010) and the
[New in 0.10.0](API_REFERENCE.md#new-in-0100)
index.

## Installation

```bash
pip install polars-statistics
```

## Quick Example

```python
import polars as pl
import polars_statistics as ps

df = pl.DataFrame({
    "group": ["A"] * 50 + ["B"] * 50,
    "y": [...],
    "x1": [...],
    "x2": [...],
})

# OLS regression per group
result = df.group_by("group").agg(
    ps.ols("y", "x1", "x2").alias("model")
)

# Extract results
result.with_columns(
    pl.col("model").struct.field("r_squared"),
    pl.col("model").struct.field("coefficients"),
)
```

## Use from Rust

`polars-statistics` builds as both a Python extension (`cdylib`) and a Rust library (`rlib`). Other Rust crates can depend on it directly and call the same statistical and regression code that the Python plugin uses — no Python boundary, no FFI overhead.

```toml
[dependencies]
polars = { version = "0.55", features = ["lazy", "partition_by"] }
polars-statistics = { git = "https://github.com/DataZooDE/polars-statistics", tag = "v0.10.0", default-features = false }
```

`polars-statistics` is not published on crates.io; depend on it via git, pinned to a
release tag. `default-features = false` disables the `python` feature, so pyo3, numpy
and pyo3-polars are not compiled at all. Pair it with the `polars` minor version of the
tag you pin (0.55 for `v0.10.0`); the minimum supported Rust version is 1.87. Every Polars expression has a public Rust
counterpart named `<name>_fit` (e.g. `ols_fit`, `vif_fit`, `logistic_predict_fit`)
under `polars_statistics::expressions`. See the [Use from Rust](https://github.com/DataZooDE/polars-statistics#use-from-rust) section of the README for a full runnable example and the complete list of `_fit` entry points.

## Examples

| Example | Description |
|---------|-------------|
| [Hypothesis Testing](examples/hypothesis-testing.md) | Check assumptions, choose tests, interpret results |
| [Regression Workflow](examples/regression-workflow.md) | Fit, summarize, predict, diagnose |
| [Group-wise Analysis](examples/group-analysis.md) | `group_by` and `over` patterns |
| [A/B Testing](examples/ab-testing.md) | Proportions, equivalence, per-segment analysis |

## What's in the Docs

| Section | Description |
|---------|-------------|
| [Getting Started](getting-started.md) | Installation and first examples |
| [API Conventions](api/conventions.md) | Common patterns across all functions |
| [Statistical Tests](api/tests/parametric.md) | 30+ hypothesis tests |
| [Regression](api/regression/linear.md) | Linear, GLM, ALM, dynamic models |
| [Model Classes](api/classes/linear.md) | Direct Python class access |
| [R Validation](validation/index.md) | R-vs-Rust numerical agreement with reference values |
| [Output Structures](api/outputs.md) | Return type definitions |

## Links

- [GitHub Repository](https://github.com/DataZooDE/polars-statistics)
- [PyPI Package](https://pypi.org/project/polars-statistics/)
- [Polars Documentation](https://docs.pola.rs/)
