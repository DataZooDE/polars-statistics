# Milestones

## v0.10.0 Upstream Wave 3 (Shipped: 2026-12-14)

**Phases completed:** 8 phases (18–25), PRs #58–#65. Executed without GSD plans (user request); phases 21, 22 and 24 were delegated to agents and reviewed.

**Key accomplishments:**

- anofox-statistics 0.4.7 → 0.10.1: every changed output R-validated on upstream `v0.10.1` fixtures (SPA consistent/upper p-values were swapped before; MCS, ICC(2) CI, one-sided t CIs, joint semi-partial correlation, Lecoutre HF ε, pairwise-t CIs, exact one-sided rank-test tails).
- anofox-regression 0.5.22 → 0.12.2 in two steps (0.8 numerics, then the 0.9 API break). Wrapper fixes: PenalizedGLM vcov dispersion was double-applied; LmDynamic `max_models` 64 → 4096; IRLS PyModel `tol` 1e-6 → 1e-8. Upstream fixes adopted and documented (elastic net solver, Poisson SEs, BKW condition severity, mgcv P-spline, BVLS, greybox ALM, NaN-row omission).
- New statistics surface (STAT-01..04): ttest_1samp, KS/AD/CvM/Epps–Singleton, ACF/PACF/Ljung–Box/Box–Pierce/Durbin–Watson, bootstrap methods + MovingBlockBootstrap, SPA/MCS fields, MCS vs `MCS::MCSprocedure`.
- New regression surface (REG-01..03): predict_se, HC/cluster vcov, nested F / ANOVA tables, Breusch–Pagan/White, partial residuals / added variable, detect_separation, LOO augment fields, and new model kwargs (GLM weights, quasi-Poisson, quantile L1, Huber joint, Theil–Sen CIs, GLMM Satterthwaite, Bayesian credible intervals).
- Stack: polars 0.55 / pyo3-polars 0.28 / pyo3 0.29 / numpy 0.29 (4 code edits); unused deps dropped; MSRV 1.87; Python `polars>=1.10,<3`, tested 1.10.0–2.2.0 with a min-version CI job.
- Docs, skills (78 routing prompts) and a consolidated CHANGELOG; 0.10.0 published to PyPI (5 wheels + sdist), smoke-tested on Python 3.9/3.12.
- Tests: 1,919 → 2,426 Python tests.

**Deferred:** large upstream families FAM-01..08 (survival, ordinal/multinomial/GLS, rms toolkit, drift, metrics, PCA/monitoring, CV paths, persistence); faer 0.24 / statrs 0.19 (DEP-01).

## v0.8.0 Claude Code Skills Plugin (Shipped: 2026-10-16)

**Phases completed:** 9 phases, 44 plans, 111 tasks

**Key accomplishments:**

- Root marketplace.json + plugin.json identity manifest + five stub SKILL.md files forming an installable Claude Code plugin shell for polars-statistics v0.8.0
- Install, two API styles, 15-row model-selection matrix, and sklearn migration table in a production SKILL.md establishing the locked frontmatter + section structure for all four Wave-2 skills
- Exhaustive signatures for 44 expression functions across 7 test families (parametric, nonparametric, distributional, correlation, categorical, modern MMD/energy, TOST equivalence) plus 10 PyModel test classes in a production SKILL.md with ICC gotcha, categorical split, and TOST bounds_type table
- One-way ANOVA (wide-format + Welch NaN gotcha), two-way ANOVA (raw-factor gotcha), repeated-measures ANOVA (balanced + sphericity), and ICC (separate-rater-column contract) in a 428-line production SKILL.md
- 1,001-line production SKILL.md covering all 43 PyModel classes in 8 families, all ~56 regression expression families (fit/summary/predict/formula/diagnostics), and the R-style formula parser, with source-confirmed signatures and mandatory gotchas
- Result-ergonomics cheat-sheet with exact unnest/struct_to_dict signatures, PyModel universal methods, unfitted-model error pattern, output-struct field reference table, and .pyi API note — spot-checked against the shipped package
- Claude Code plugin (marketplace + plugin manifest + 5 skill cheat-sheets) now ships inside the built `polars-statistics` wheel via a maturin python-source copy at `python/polars_statistics/_plugin/`, proven by a clean-venv install and gated against drift by a new CI lint step.
- Bumped anofox-statistics 0.4.2→0.4.6 and anofox-regression 0.5.13→0.5.16, and pinned every R-matching behaviour change from the intervening releases (Tweedie NaN-AIC, Ridge sandwich SE, OLS logLik, no-intercept R2, RANSAC/NegBin/Gamma/Theil-Sen inference, Shapiro-Wilk/Kendall/binomial/Fisher/Mann-Whitney exactness, and panic-free non-finite handling) with 60 new R-reference/non-finite tests.
- Exposed Cohen's d (student/Welch/paired + one-sample), the rank-biserial effect-size family (two-sample, matched-pairs, from-U), confidence-level control on binomial/proportion/Fisher tests, and R `fisher.test`-semantics conditional Fisher's exact test — all validated against R references.
- Huber and RANSAC gain selectable, R/MASS-validated inference with Option-safe getters; RANSAC hands back its inlier-rows fit as a real OLS object; Theil-Sen's classical pairwise-median estimator is now selectable; and OLS/WLS/Ridge expose a shared variance-factor/leverage API with Ridge's lambda>0 sandwich inference readable for the first time.
- Updated the hypothesis-tests, results, regression, and getting-started Claude Code skill cheat-sheets to document every new Plan 02/03/04/05 API surface (effect sizes, Jarque-Bera, bootstrap CIs, Huber/RANSAC/GLMM inference, RANSAC inlier_fit, variance_factor/leverage_new) plus the R-parity behaviour-change gotchas, with every signature and output field verified against the live runtime and the full Phase 15 harness green.
- New Effect Sizes & Bootstrap CIs page plus R-parity behaviour-change notes across all statistics and regression API pages, strict mkdocs build green
- Recorded the full upstream crate refresh for users: a Keep-a-Changelog `[Unreleased]` entry with a dedicated "Behaviour changes" section, README surface updates for every new builder/PyModel option, the legacy API reference's `conf_level`/`fisher_exact_conditional` additions, and a consolidated R-validation table for every newly validated capability — with no version numbers changed.
- Locked the anofox-statistics 0.4.5/0.4.6 Hodges-Lehmann estimate/CI, exact-distribution overflow, exact-gating thresholds, and `mcnemar_exact` binomial-CDF fix with 136 new R-reference tests, including a byte-identical 126-row upstream R fixture.
- Bumped anofox-statistics/anofox-regression to 0.4.7/0.5.22, added 11 R-reference tests locking the 0.5.19-0.5.21 OLS/WLS/LARS aliasing and GLM intercept-inference behaviour changes, and refreshed every doc example/page those changes (and two pre-existing stale values) falsified — zero test failures caused by the bump itself.
- `PenalizedGLM` PyO3 class + `ps.penalized_glm`/`ps.penalized_glm_formula` Polars expressions expose anofox-regression 0.5.22's family-generic penalized GLM engine (6 families, Gaussian/Laplace priors, 3 covariance types, offset, Poisson quasi-dispersion), validated coefficient-for-coefficient against the upstream R fixture on both layers.
- `ps.mann_whitney_u`/`ps.wilcoxon_signed_rank` now return the Hodges-Lehmann estimate and confidence interval as trailing struct fields, validated against R on all 126 upstream reference cases at the expression layer (previously only the PyModel classes exposed them).
- `ps.penalized_glm_summary`/`ps.penalized_glm_predict` complete the penalized GLM expression family with R-validated confidence intervals (intercept inference read directly from upstream, never recomputed) and response/link-scale predictions, including a fix for a subtle NaN-offset-vs-link-clamp interaction found while testing.
- Three new mkdocs pages (penalized-glm.md, survival.md expressions, classes/survival.md) plus eight updated reference pages document the full Phase 16.2 surface — every builder, kwarg, and output struct confirmed against the live `polars_statistics` import, not docstrings.
- CHANGELOG `[Unreleased]`, README, the legacy API reference, and the R-validation page now record the full Phase 16.2 surface (PenalizedGLM, AFT, the widened Mann-Whitney/Wilcoxon struct) and the 0.5.19-0.5.21 upstream behaviour changes (lm-style aliasing, GLM intercept inference, probit precision), with zero version strings touched and a strict mkdocs build.
- All five `polars-statistics` Claude Code skill cheat-sheets (regression, hypothesis-tests, results, getting-started, ROUTING.md) now document the full Phase 16.2 surface — PenalizedGLM, AFT, and the widened Mann-Whitney/Wilcoxon struct — plus the anofox-regression 0.5.19-0.5.21 behaviour changes, with every fenced python example executing against the live package and the full phase gate green.
- R-validated `p_adjust`, `ptukey`/`qtukey`, and long-format `tukey_hsd`/`pairwise_t_test`/`dunn_test` Polars expressions wrapping anofox-statistics 0.4.7's `posthoc` module, matching R on all 2,145 upstream reference rows.
- Surfaces R's full `summary.glm`/`summary.lm`/`confint.default` coefficient table (intercept row included) as additive getters on 10 PyModel classes, validated against the anofox-regression 0.5.22 `m1a_validation.rs` R fixture (mtcars/warpbreaks) to rel 1e-6/1e-8.
- GLMM gains negative-binomial/Gamma/Tweedie families, offsets, and per-factor random slopes with full covariance/SD/BLUP accessors, all validated against lme4 2.0.1 on anofox-regression 0.5.22's `glmm_families_validation.rs` fixture (cases H through P).
- `ps.eb_shrink(estimate, std_error, method="dl", tau_squared=None)` exposes anofox-regression 0.5.17's DerSimonian-Laird random-effects shrinkage as a row-aligned Polars expression, matching `metafor::rma(method = "DL")`/`blup()` to 1e-10 on both the upstream YI/SEI fixture and the 13-trial `metafor::dat.bcg` reference.
- `ps.augment` exposes `anofox-regression`'s `diagnostics::augment` (R `broom::augment`) as one row-aligned expression for all nine Augmentable models plus `OLS.augment`/`WLS.augment` PyModel methods, validated against R 4.6.1 on the mtcars/warpbreaks m1a fixture and cross-checked against the pre-existing piecewise OLS diagnostics.
- All eight GLM PyModel classes (Poisson, Logistic, Probit, Cloglog, LogisticRegression, NegativeBinomial, Tweedie, Gamma) now expose `.augment(x, y, residual_type=None)` — R-validated per-observation `broom::augment` diagnostics, delegated through the shared `augment_dict` helper and parity-checked against `ps.augment(..., model=<same model>)`.
- OLS/WLS now expose R `lm`'s configurable rank-deficiency tolerance (`alias_tolerance`, default `1e-7`) on both PyModel classes and the full `ols`/`wls` expression family (fit, summary, predict, formulas), and LARS reports R-consistent `adj_r_squared`/`mse`/`rmse`.
- Added a `model_info` getter (`{"model_type": str, "family": str | None, "link": str}`) to all 30 PyModel classes whose upstream fitted type implements anofox-regression's `HasModelInfo`, via one shared `model_info_dict` helper.
- Two new mkdocs pages (post-hoc tests & multiple comparisons; empirical-Bayes shrinkage) plus updates to diagnostics, linear, summary-predict, formula, GLM/linear model-class, outputs, and index pages document every capability added across 16.3-01 through 16.3-08 — every signature, default, and struct field verified against the live package, and every runnable example executed, with a strict mkdocs build green throughout.
- Records the full 16.3 Upstream API Wave 2 surface (post-hoc tests, p_adjust/ptukey/qtukey, augment, eb_shrink, GLMM families/offsets/random-slopes, model_info, GLM/OLS/WLS intercept inference, alias_tolerance, LARS fit statistics) in CHANGELOG.md [Unreleased], README.md, docs/API_REFERENCE.md, and a new R-validation section in docs/validation/index.md, with no version bump.
- All five polars-statistics Claude Code skills and ROUTING.md updated to cover the 16.3 upstream API wave (post-hoc tests, augment, model_info, GLMM additions, alias_tolerance, eb_shrink), with a validated COVERAGE.md and a fully green phase gate — closing out Phase 16.3.
- `python/polars_statistics/**` is ruff-clean (390 of 460 baseline findings fixed, 0 suppressions), with PEP 604 annotations under `from __future__ import annotations` and a behaviour-neutral AST/API-fingerprint proof.
- `tests/`, `examples/`, `scripts/verify_skill_examples.py`, and `docs/assets/` are ruff-clean (0 findings) — 84 non-package findings fixed with zero suppressions, 21 unfitted-model tests strengthened from bare `Exception` to `RuntimeError(match="not fitted")`, and every autofix proven behaviour-neutral (AST-equal, byte-identical plots, unchanged pytest counts on 3.9 and 3.12).
- `uv run ruff check .` exits 0 repo-wide and is now a pinned CI gate — the generated type stub is lint-clean because its generator was fixed (not suppressed), `.planning/` is excluded with a documented reason, and the full phase gate (cargo, pytest on 3.9/3.12, stub drift, skill harness, mkdocs --strict, mypy, API fingerprint, AST guard) is green with zero version drift.
- Repository is a verified 0.8.0 release candidate: every version source aligned, an automated alignment check added, the stale getting-started skill note fixed, CHANGELOG finalized, and all 16 CI-equivalent local gate steps plus a 3.9/3.12 clean-venv wheel+sdist smoke passed on one HEAD — nothing pushed.
- Pushed `release/v0.8.0` (253 commits / 340 files ahead of `origin/main`) from local main as a plain fast-forward, opened PR #48 into `main`, and all 18 CI-workflow jobs passed on the first run — no fix commits needed; PR #47's predicted `ci.yml` conflict turned out to be a clean git auto-merge instead.
- PR #48 merged into GitHub main as a merge commit (`fd52d07`) after a clean pre-merge re-check; the merged tree checks out at 0.8.0 across all 18 version sources, the plugin marketplace manifest is live on main, and local main now contains origin/main via a non-destructive merge — nothing rebased, reset, or force-pushed.
- User declined the optional TestPyPI dry run (stale stored-token auth risk, redundant with the production build matrix); recorded as `declined` with zero GitHub writes, clearing the way for 17-05's production publish.
- polars-statistics 0.8.0 shipped to production PyPI via the OIDC trusted-publishing pipeline (publish run 38824647551, all 6 build jobs + PyPI upload succeeded); tag/release v0.8.0 pin the exact reviewed merge commit, and clean-venv smoke on Python 3.12 and 3.9 confirms the bundled Claude Code skills plugin installs and works from the real package index.


**Audit:** `tech_debt` with 25/25 requirements satisfied, 9/9 phases verified, 13/13 integration contracts and 5/5 E2E flows passing. See `milestones/v0.8.0-MILESTONE-AUDIT.md`. Closeout type: verified_closeout (no open artifacts).

**Release:** polars-statistics 0.8.0 on PyPI. Tag `v0.8.0` is on merge commit `fd52d07` (PR #48).

**Accepted tech debt:** On Python 3.9, `typing.get_type_hints()` resolves for fewer public builders (11 of 204, down from 60) after the PEP 604 modernisation (16.4 T-16.4-03). Also: the skill-example harness is not gated in CI; Nyquist VALIDATION.md files are still `draft`.

**Deferred:** UPST-11 (anofox-statistics 0.4.8+ / anofox-regression 0.5.23+, moved to v0.9.0) and FCST-01 (anofox-forecast).

**Follow-ups:** delete the remote branch `release/v0.8.0`; remove the stale worktree `.claude/worktrees/agent-a88ea0e6ef2dbcd4c`; rebase PR #47; bump `conda/meta.yaml` (still 0.4.0).

---
