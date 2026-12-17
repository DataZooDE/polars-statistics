# Full-Coverage Roadmap

**Created:** 2026-12-14, after v0.10.0
**Goal:** every public capability of `anofox-statistics` 0.10.1 and `anofox-regression` 0.12.2 is exposed through the Python API, correctly, documented and R-validated. This is the project's core value, which v0.10.0 deliberately did not complete.

**Evidence:** two audits, which are the source of truth for scope:
- [`COVERAGE-AUDIT-STATISTICS.md`](COVERAGE-AUDIT-STATISTICS.md) covers anofox-statistics: 160 capabilities, of which 60 are exposed, 26 partial and 74 missing.
- [`COVERAGE-AUDIT-REGRESSION.md`](COVERAGE-AUDIT-REGRESSION.md) covers anofox-regression: 218 capabilities, of which 60 are exposed, 24 partial and 134 missing. That is about 28% reachable, and about 95–110 new Python functions or classes are needed.

Family IDs below are **S-A…S-G** for statistics and **R-F1…R-F20** for regression, as defined in the audits.

## Status

**Released:** 0.14.0 (2026-12-16) shipped the v0.12.0 and v0.13.0 milestones together with
phase 1 of the v0.14.0 rms toolkit; 0.12.0 and 0.13.0 were never published separately.
0.14.1 (2026-12-16) fixed `import polars_statistics` without numpy. Because 0.14.0 is
taken, the rest of the rms toolkit moves to **0.15.0** and the plumbing milestone to
**0.16.0** (see Milestones).

- **v0.14.0 rms toolkit, phase 1 — released in 0.14.0** (#79): R-F10 (`rcs`, `lsp`,
  `bspline`, knot helpers, formula spline terms, the `ps.Terms` structure, per-term
  `anova_kwargs`) and R-F15 (Box–Cox, smearing, `areg` / `Areg`). Deferred to phase 2, per
  `TERMS-DESIGN.md`: `Terms.with_knots` (frozen knots), categorical terms, spline terms in
  interactions.
- **v0.13.0 — released in 0.14.0** (#77, #78): S-E (univariate drift), S-F (embedding
  drift), S-G (calibrators, PCA, reconstruction drift, threshold bands, CBPE).
- **v0.12.0 — released in 0.14.0** (#75, #76; docs refresh in the v0.12.0 docs PR): R-F7 (ordinal,
  continuation-ratio, multinomial), R-F8 (GLS), R-F16 (mediation), R-F3 (accuracy indexes),
  S-B (classification scores, ROC / PR / calibration curves, AUC null tests; the
  `IsotonicCalibrator` / `PlattCalibrator` calibrators moved to S-G, v0.13) and S-C (metric
  suites). Left open, per the PR reports:
  - **Moved to a later milestone:** ordinal `penalty_matrix` (custom per-term penalties,
    with the `ps.Terms` design in R-F10 / R-F12) and `pentrace` (R-F12, v0.15); the
    `from_parts` / `from_information` / serde rebuild constructors of the new classes
    (R-F18, v0.16); the calibrators (S-G, v0.13).
  - **Missing upstream:** multinomial standard errors (upstream reports none); partial AUC
    (in neither crate; `partial_auc_reference.csv` holds partial correlations and AUC null
    quantiles).
- **v0.11.0 — released** (#70, #71, #72; docs refresh #73): S-A, S-D, R-F1,
  R-F2, R-F4, R-F6 (except `calibrate_cph`) and R-F17. The kappa naming issue below is
  resolved: `statistic` is now the z value and the SE moved to a new `se` field.
  Left open, per the PR reports:
  - **Moved to a later milestone:** `calibrate_cph` (R-F9, v0.15 with validate/calibrate);
    `kaplan_meier` extras (entry, weights, cluster, strata, robust SE).
  - **Upstream-only or missing upstream:** GLM partial residuals (upstream supports them
    for penalized-GLM fits only); `press` on GLMs (NaN upstream); PSpline `eval` /
    `mean_se` (private upstream; `predict_interval` covers them); quantile and isotonic
    predict intervals (NaN upstream); `na_action` on `LogisticRegression`; NaN-row
    dropping when weights or an offset are set; the Cohen's kappa SE, which differs from
    `psych::cohen.kappa` (exposed as-is, strict xfail, to be filed upstream).
  - **Not done:** `vcov_type` on the `penalized_glm` / `aft` fit expressions and on
    `aft_predict_*` (no SE in those outputs); Huber summary/predict expressions; expression
    kwargs for OLS `rank_tolerance` and LmDynamic `auto_span` (classes only).
  - **Won't do:** `bootstrap_ci` with a custom statistic and `PermutationEngine` (a Rust
    closure can't cross the Polars plugin boundary); `rank` (Polars `rank("average")`).

## Naming issue to resolve in v0.11.0 (resolved)

`cohen_kappa`, `cramers_v`, `phi_coefficient` and `contingency_coef` return the **standard
error** in the field named `statistic`, and they drop the upstream z value and confidence
interval. This is documented (`struct{estimate, statistic (se), p_value}`), so it is not
silently wrong output, but the name is misleading. Fix it in v0.11.0 (family S-A):
- add trailing `se`, `z` and `ci_lower` / `ci_upper` fields;
- then either make `statistic` the z value (a documented behaviour change), or keep it and
  deprecate it.

Decide which when planning v0.11.0.

## Milestones

Each milestone is one minor release and goes through the established process: one PR per phase, upstream R fixtures copied byte-identically and sha256-pinned, the docs/skills refresh, then the PyPI release.

| Milestone | Theme | Families | Size |
|---|---|---|---|
| **v0.11.0** | Complete what's already wrapped, plus survival | S-A (missing fields and options on existing tests), R-F1 (missing options/accessors on existing models), R-F2 (quantile inference), R-F17 (`na_action`), R-F4 (GLM cluster vcov, LR/score tests), S-D and R-F6 (Kaplan–Meier, log-rank / `survdiff`, Cox PH, `cox_zph`, AFT curves) | L |
| **v0.12.0** | New model families and model evaluation | R-F7 (ordinal, continuation-ratio, multinomial), R-F8 (GLS), R-F16 (mediation), R-F3 (accuracy indexes), S-B and S-C (classification scores, ROC/PR/calibration curves, metric suites) | L |
| **v0.13.0** | Drift and monitoring | S-E (univariate drift), S-F (embedding drift), S-G (calibrators, PCA, reconstruction drift, threshold bands, CBPE) | XL |
| **v0.14.0** | rms toolkit, phase 1 (released) | R-F10 (splines plus a `ps.Terms` term structure), R-F15 (Box–Cox, areg) | L |
| **v0.15.0** | rms toolkit, phase 2 | `Terms.with_knots` and categorical terms, then R-F11 (Wald anova.rms, fastbw, effects, nomogram), R-F12 (pentrace, penalized OLS, ordinal `penalty_matrix`), R-F9 (validate / calibrate / bootcov, `calibrate_cph`) | XL |
| **v0.16.0** | Plumbing and completion | R-F5 (regularisation paths, CV, lowess), R-F14 (reduction: spearman2, varclus, redun, PCA, transcan), R-F13 (aregImpute and Rubin pooling), R-F18 (pickle persistence, **last** so it covers every class), R-F19 and R-F20 | L |

The milestones are ordered so that each one can ship on its own and nothing depends on a later one:
- v0.11 makes existing users' models complete.
- v0.12 adds the model families most often asked for.
- v0.13 is largely independent of the other milestones.
- v0.14 / v0.15 need a term-structure design that the earlier milestones don't.
- v0.16 adds persistence once every model class exists.

## Design decisions to settle (in the milestone that needs them)

- **Fitted reference objects** (calibrators, PCA, CBPE, reconstruction drift): fit a PyO3 class on the reference data, then pass its fitted parameters into the expressions, so a `group_by(chunk)` can share one reference. Detail in the statistics audit, §design.
- **Term structure** (rms toolkit): a `ps.Terms` object built from the existing formula parser plus `rcs()` / `lsp()` terms. This needs a spike before v0.14.
- **Callback APIs** (validate, bootcov, smearing): one wrapper per model kind rather than accepting arbitrary Python callables.
- **Multiple imputation:** a class that returns the imputed datasets. It doesn't fit the expression model.
- **Won't-do candidates:** closure-based `PermutationEngine` and a custom-statistic `bootstrap_ci`, since Python callbacks into Rust hot loops have poor value. Document them as out of scope.

## Notes

- Before porting the regression tests, check each upstream fixture at tag `v0.12.2`. The local checkout is at v0.11.0+6.
- Phase numbering continues at 26.
- Each milestone keeps the v0.10.0 gates:
  - clippy, default and no-default-features
  - minimum-polars CI
  - skill examples and the drift check
  - `mkdocs --strict`
  - the version-alignment check
