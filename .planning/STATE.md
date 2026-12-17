---
gsd_state_version: "1.0"
milestone: v0.15.0
milestone_name: rms toolkit, phase 2
status: planning
last_updated: "2026-12-17T09:00:00.000Z"
last_activity: 2026-12-17
progress:
  total_phases: 8
  completed_phases: 8
  total_plans: 0
  completed_plans: 0
  percent: 100
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-11)

**Core value:** Every public statistical capability in the backing `anofox-*` crates is exposed through the Polars/Python API — correctly, documented, tested, and shipped to PyPI.
**Current focus:** 0.14.1 on PyPI (2026-12-16). Next: v0.15.0, rms toolkit phase 2 (`Terms.with_knots`, categorical terms, R-F11, R-F12, R-F9). Milestones and status: `.planning/research/COVERAGE-ROADMAP.md`.

## Current Position

Phase: v0.15.0 not started (one PR per family, as in v0.11–v0.14)
Plan: — (v0.11–v0.14 were executed without GSD plans, one PR per coverage family)
Status: 0.14.1 on PyPI — 0.11.0 (#70–#74), 0.14.0 (#75–#81, includes the unpublished v0.12/v0.13 milestones), 0.14.1 (#82)
Last activity: 2026-12-16 — v0.14.0 and v0.14.1 released

Progress: [██████████] 100%

## Milestone Roadmap (v0.10.0)

Execution order: 18 → 19 → 20 → 21 → 22 → 23 → 24 → 25

| Phase | Name | Requirements |
|-------|------|--------------|
| 18 | anofox-statistics 0.10.0 Upgrade | UPST-11, UPST-12 |
| 19 | anofox-regression 0.8 Numerics | UPST-13 |
| 20 | anofox-regression 0.12.2 API Migration | UPST-14 |
| 21 | New Statistics Surface | STAT-01..04 |
| 22 | New Regression Surface | REG-01..03 |
| 23 | Polars / PyO3 Stack Upgrade | STACK-01..03 |
| 24 | Docs & Skills Refresh | DOC-01, SKILL-07 |
| 25 | Release 0.10.0 | REL-09, REL-10 |

## Performance Metrics

**Velocity:**

- Total plans completed: 66
- Average duration: — min
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| 1 | 2 | - | - |
| 2 | 1 | - | - |
| 3 | 4 | - | - |
| 4 | 6 | - | - |
| 5 | 4 | - | - |
| 6 | 5 | - | - |
| 13 | 1 | - | - |
| 14 | 5 | - | - |
| 15 | 1 | - | - |
| 16.1 | 9 | - | - |
| 16.2 | 8 | - | - |
| 16.3 | 11 | - | - |
| 16.4 | 3 | - | - |
| 16 | 1 | - | - |
| 17 | 5 | - | - |

**Recent Trend:**

- Last 5 plans: —
- Trend: —

*Updated after each plan completion*
**Per-Plan Metrics:**

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|
| Phase 01 P01 | 10 | 1 tasks | 1 files |
| Phase 01 P02 | 9 | 2 tasks | 1 files |
| Phase 02-public-api-audit P01 | 12 | 1 tasks | 1 files |
| Phase 03-statistics-api-parity P01 | 5400 | 4 tasks | 6 files |
| Phase 03-statistics-api-parity P02 | 10m | 2 tasks | 2 files |
| Phase 03-statistics-api-parity P03 | 7 | 2 tasks | 4 files |
| Phase 04-regression-api-parity P01 | 4 | 2 tasks | 4 files |
| Phase 04-regression-api-parity P02 | 56m | 3 tasks | 7 files |
| Phase 04-regression-api-parity P03 | 5896 | 3 tasks | 7 files |
| Phase 04-regression-api-parity P04 | 8 | 3 tasks | 10 files |
| Phase 04-regression-api-parity P05 | 10m | 3 tasks | 11 files |
| Phase 05-documentation P01 | 8 | 2 tasks | 5 files |
| Phase 05-documentation P02 | 8 | 3 tasks | 9 files |
| Phase 05-documentation P03 | 5 | 2 tasks | 9 files |
| Phase 05-documentation P04 | 3 | 1 tasks | 2 files |
| Phase 06 P02 | 10 | 2 tasks | 2 files |
| Phase 06 P03 | 20 | 3 tasks | 10 files |
| Phase 06 P04 | 15 | 2 tasks | 1 files |
| Phase 14 P01 | 4 | 1 tasks | 1 files |
| Phase 14 P02 | 9min | 1 tasks | 1 files |
| Phase 16.1 P01 | 34min | 3 tasks | 9 files |
| Phase 16.1 P02 | 25min | 3 tasks | 10 files |
| Phase 16.1 P03 | 55min | 3 tasks | 10 files |
| Phase 16.1 P09 | 10min | 2 tasks | 2 files |
| Phase 16.1 P04 | 42min | 3 tasks | 10 files |
| Phase 16.1 P05 | 20min | 3 tasks | 12 files |
| Phase 16.1 P06 | 46min | 2 tasks | 5 files |
| Phase 16.1 P07 | 8min | 3 tasks | 14 files |
| Phase 16.1 P08 | 8min | 2 tasks | 4 files |
| Phase 16.2 P01 | 45min | 3 tasks | 7 files |
| Phase 16.2 P02 | 50min | 3 tasks | 13 files |
| Phase 16.2 P03 | 22min | 2 tasks | 7 files |
| Phase 16.2 P04 | 50min | 2 tasks | 7 files |
| Phase 16.2 P05 | 2h 10min | 3 tasks | 12 files |
| Phase 16.2 P06 | 20min | 3 tasks | 11 files |
| Phase 16.2 P07 | 16min | 2 tasks | 4 files |
| Phase 16.2 P08 | 25min | 2 tasks | 5 files |
| Phase 16.3 P01 | 40min | 3 tasks | 13 files |
| Phase 16.3 P02 | 35min | 3 tasks | 14 files |
| Phase 16.3 P03 | 50min | 3 tasks | 4 files |
| Phase 16.3 P04 | 25min | 2 tasks | 7 files |
| Phase 16.3 P05 | 50min | 3 tasks | 11 files |
| Phase 16.3 P06 | 30min | 3 tasks | 10 files |
| Phase 16.3 P07 | 38min | 3 tasks | 8 files |
| Phase 16.3 P08 | 20min | 3 tasks | 35 files |
| Phase 16.3 P09 | 35min | 3 tasks | 13 files |
| Phase 16.3 P10 | 25min | 2 tasks | 4 files |
| Phase 16.3 P11 | 35min | 3 tasks | 6 files |
| Phase 16.4 P01 | 6min | 3 tasks | 15 files |
| Phase 16.4 P02 | 6min | 3 tasks | 42 files |
| Phase 16.4 P03 | 9min | 3 tasks | 4 files |
| Phase 16-wheel-bundling P01 | 15min | 3 tasks | 10 files |
| Phase 17 P01 | 50min | 3 tasks | 10 files |
| Phase 17 P02 | 35min | 3 tasks | 0 files |
| Phase 17 P03 | 20min | 3 tasks | 0 files |
| Phase 17 P04 | 5min | 2 tasks | 0 files |
| Phase 17 P05 | 55min | 3 tasks | 0 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Milestone (v0.10.0): Upgrade plus small surface only. Large upstream families (FAM-01..08) are deferred to later milestones.
- Milestone (v0.10.0): Behaviour-change policy is "adopt + document + R-reference test", with no FutureWarnings (same as v0.8.0).
- Roadmap (v0.10.0): anofox-statistics goes first (Phase 18). It has no compile breaks and is the lowest risk.
- Roadmap (v0.10.0): anofox-regression is split into the 0.8 numerics step (Phase 19) and the 0.9 → 0.12.2 API step (Phase 20), so R-fixture failures are never mixed with compile errors.
- Roadmap (v0.10.0): The new statistics surface (21) and regression surface (22) come before the stack upgrade (23). All statistical work and R validation then happen on the trusted polars 0.52 / pyo3 0.26 stack, and STACK-01's "behaves identically" check runs against the largest suite. The stack's unverified size cannot block the user-visible surface. The cost is that the Phase 21–22 expressions are migrated mechanically in Phase 23 along with the 323 existing ones.
- Roadmap (v0.10.0): Phase 23 (stack) is the last code-migration phase. Docs and skills (24) are verified against the final post-stack build, and release (25) comes last.
- Roadmap (v0.10.0): Phases 18–20 add their changed outputs to the CHANGELOG `[Unreleased]` "Behaviour changes" list as they land. Phase 24 consolidates the list into `[0.10.0]`.

<details>
<summary>Archived decisions from v0.6.0 / v0.7.0 / v0.8.0 (reference; full per-phase detail in .planning/milestones/)</summary>

- Milestone (v0.8.0): Package the full API as Claude Code skills — a plugin + marketplace mirroring anofox-forecast.
- Milestone (v0.8.0): 5 skills grouped by capability family (hypothesis-tests, anova, regression, results, getting-started).
- Milestone (v0.8.0): Plugin/marketplace layout mirrors anofox-forecast — root `.claude-plugin/marketplace.json` + `plugins/polars-statistics/` with `plugin.json` and `skills/`; `user-invocable: false` auto-surfaced skills.
- Milestone (v0.8.0): Bundle skills into the wheel (maturin package data) + publish 0.8.0 to PyPI; additive → minor bump.
- Roadmap (v0.8.0): Sequential technical-stage phases — scaffolding first (13), author skills (14), dedicated accuracy pass (15), wheel bundling (16), release last (17). Mirrors prior milestones' "release-last" pattern.
- Roadmap (v0.8.0): SKILL-01..06 grouped into a single authoring phase (14) since the five cheat-sheets share frontmatter/structure conventions and benefit from being written together with live example checks.
- Roadmap (v0.8.0): VERIFY-01/02 kept as a dedicated phase (15) so "every example runs" is a gate, not an afterthought inside authoring.
- Scoped cargo update (-p flags) prevents polars/pyo3 version churn from unrelated dep bumps
- No wrapper source reconciliation needed for anofox 0.5.4->0.5.13 bump — all call-site symbols stable
- ICC stub classified as exposed-but-stubbed; Phase 3 implemented real matrix-input ICC (validated vs Shrout & Fleiss ICC(2,1)=0.71)
- one_way_anova uses separate-group-Series input; factor/subject/condition encoding uses rank(dense)-1 per-column 0-indexed codes
- Reuse stats_output_dtype for energy_distance_nd; icc re-exported at crate root
- GammaRegressor::builder() pattern mirrors PyTweedie; GLMM fit(x,y,group) accepts Vec<u64> for 32/64-bit portability
- FactorSummary exposed as Python list[dict]; dispersion_output_dtype single-field struct for consistency
- fit_from_accumulator confirmed exact method name in OLS/Ridge solvers
- icc matrix-input contract change documented as Breaking Change (correlation.md)
- v0.6.0 stuck-release root cause: version bump reached only Cargo.lock; fixed by aligning Cargo.toml/pyproject.toml/`__version__` + re-pointing tag — carried into REL-07 as a hard requirement (all version sources aligned)
- [Phase 14]: 14-01: Frontmatter contract locked — four fields only (name, description, version 0.8.0, user-invocable false); Wave-2 plans copy verbatim
- [Phase 14]: 14-01: Section structure locked — Overview / When-to-use / API-Reference / Worked-Examples / Gotchas / See-also for all five SKILL.md files
- [Phase 14]: Forecast functions excluded from hypothesis-tests skill; ICC gotcha documented inline under Group D; categorical split into scalar-arg vs contingency-table-column subgroups
- [Phase 16.1]: 16.1-01: Cargo.lock is gitignored (library-crate convention) — version pins verified on disk via grep, not committed to git
- [Phase 16.1]: 16.1-02: fisher_exact schema widening (statistic/p_value -> +ci_lower/ci_upper) required zero existing-test edits. — Backward-compatible additive struct field; membership-style assertions kept passing unmodified.
- [Phase 16.1]: 16.1-03: resumed stalled executor's uncommitted Task 1 work after reviewing it matched the plan exactly
- [Phase 16.1]: 16.1-03: Tasks 1/2 edits to shared files temporarily set aside/restored per-task (not git stash) to keep each commit's rebuild+verify scoped to only that task's code
- [Phase 16.1]: 16.1-09: Fixture copied byte-identically from upstream release commit 3ab3bec exactly as the plan specified; no fallback commit needed.
- [Phase 16.1]: 16.1-09: Split the plan's single test file into two commits aligned with the plan's two <task> blocks to keep per-task git history atomic.
- [Phase 16.1]: 16.1-04: bootstrap_mean_ci/bootstrap_ci Python builders cast x to Float64 before the non-finite filter (int64 columns otherwise fail the plugin's Float64 dtype check), matching exprs/modern.py's existing pattern.
- [Phase 16.1]: 16.1-05: PyWLS/PyRidge.fitted narrowed from Box<dyn FittedRegressor> to concrete FittedWls/FittedRidge so variance_factor()/leverage_new() (inherent, not trait methods) are callable — Required to implement the requested variance_factor/leverage_new API at all; both solvers' Regressor::Fitted associated type was already concrete, so this is a behavior-preserving type-narrowing (confirmed by full green suite).
- [Phase 16.1]: 16.1-05: Huber MASS reference p-value assertion relaxed to 0.0 <= p < 1.0 (fixture's huge t-stat underflows p to exactly 0.0 in f64 — numerically correct, matches upstream crate's own reference test which asserts no p-value)
- [Phase 16.1]: 16.1-06: Computed hypothesis-tests Overview function count (44 -> 52) programmatically from live exprs/*.py modules; documented methodology inline. — Keeps the count auditable as the API surface grows instead of hand-maintaining a stale number.
- [Phase 16.1]: 16.1-06: Placed new 'Group I — Effect Sizes & Bootstrap CIs' section between Group G and Group H (kept letter I, did not renumber H onward). — Matches the plan's explicit placement discretion and the literal acceptance-criteria grep.
- [Phase 16.1]: 16.1-06: Extended hypothesis-tests and regression skill descriptions for the new inference/diagnostics prompt families. — ROUTING.md's new rows route on explicit phrase match rather than loosely-related existing wording.
- [Phase 16.1]: 16.1-07: Resumed stalled executor (3 task commits present, no SUMMARY) — re-verified every task's verify/acceptance gate against HEAD instead of trusting the stall point; all passed, no fix commits needed
- [Phase 16.1]: 16.1-07: Did not flip UPST-02/UPST-04 to Complete in REQUIREMENTS.md — both are shared with 16.1-08 (CHANGELOG + README/API_REFERENCE/validation page), which has not executed yet
- [Phase 16.1]: 16.1-08: Consolidated every new R-validated capability into a single 'Upstream Refresh (v0.8.0)' table in docs/validation/index.md rather than editing each existing per-test prose section individually. — Keeps every new reference/tolerance pair in one place and matches the plan's literal acceptance-criteria greps without restructuring the page's existing narrative style.
- [Phase 16.2]: 16.2-01: Single combined cargo update -p call (not two sequential --precise calls) avoids reproducible windows-sys lockfile churn from re-querying the crates.io index twice
- [Phase 16.2]: 16.2-01: Set git.allow_default_branch_commits=true to formalize this project's existing trunk-based (branching_strategy: none) workflow
- [Phase 16.2]: 16.2-01: Version bump to 0.4.7/0.5.22 caused zero test failures; behaviour-change inventory proven by 11 new R-reference tests, not by fixing broken assertions
- [Phase 16.2]: 16.2-02: PenalizedGLM PyModel stores pre-parsed typed fields (PenalizedGlmFamily/Vec<PriorSpec>/VcovType) and replicates build_penalized_glm's option chain directly rather than re-parsing a PenalizedGlmKwargs at fit time, since the PyModel validates eagerly at construction (immediate ValueError), while the expression's kwargs struct necessarily re-parses per row-group fit.
- [Phase 16.2]: 16.2-02: vcov getter scaled by penalized_glm_covariance_scale (1.0 for NegativeBinomial, fitted.dispersion() otherwise) so sqrt(diag(vcov)) always equals the reported std_errors -- confirmed exactly (rel 1e-12) for Gamma, NegativeBinomial, and quasipoisson Poisson.
- [Phase 16.2]: 16.2-02: Ridge lambda_=4.0 confirmed numerically IDENTICAL to a N(0, 1/sqrt(4)) prior and the Laplace prior proximal soft-threshold confirmed to zero the coefficient exactly with a NaN SE -- both matched the plan's assumed behaviour exactly, no fallback/deviation needed.
- [Phase 16.2]: 16.2-03: Hoisted the inline tolerance-check closure to a module-level _assert_close_or_inf helper so the expression-layer R parity test could reuse the PyModel-class parity test's infinite-sign/tolerance logic — avoid duplicating the 126-case tolerance rule across two tests
- [Phase 16.2]: 16.2-03: [Rule 1] Fixed test_nonfinite.py's whole-dict equality assertion broken by the widened struct's NaN estimate/ci_lower/ci_upper fields (NaN != NaN under ==) with pytest.approx(nan_ok=True) — keeps the full suite green without loosening the assertion's intent
- [Phase 16.2]: 16.2-04: A null offset always forces a NaN prediction via an explicit offset_null_mask, never by relying on NaN arithmetic propagating through a family's inverse-link — PoissonLink::link_inverse clamps via f64::max for numerical stability, which silently replaces a NaN operand with the clamp floor (1e-14) instead of propagating it -- found via a failing test during Task 2.
- [Phase 16.2]: 16.2-05: log_scale_wald reproduces upstream's laplace::inference Wald formula for the AFT summary's log_scale row only; the intercept and feature rows are read directly from upstream's AftInference fields, never recomputed — verified identical on upstream's module-doc example via a crate unit test.
- [Phase 16.2]: 16.2-05: A null event, under null_policy=drop_y_zero_x, excludes the row from the AFT fit (via the masked-time null-policy split) but still predicts it, since the four predict methods only read x — unlike penalized_glm's offset, which is required by every prediction and always forces NaN.
- [Phase 16.2]: 16.2-06: Converted four illustrative-but-non-runnable python fences on classes/survival.md to text fences after the tracer exec gate caught undefined-name references — Only genuinely self-contained, runnable examples stay as python blocks on the three new pages, per the plan's execution contract
- [Phase 16.2]: 16.2-06: Fixed a wrong double-hyphen anchor guess for the new 'Mann-Whitney / Wilcoxon Output' heading by inspecting the built HTML's id= attribute — mkdocs/pymdownx's slugifier collapses '/' without a double hyphen; guessing would have shipped broken internal links
- [Phase 16.2]: 16.2-07: README fit-function list split one-name-per-line (not comma-joined) so the literal line-counting acceptance grep for the 9 new Rust *_fit names reaches its threshold
- [Phase 16.2]: 16.2-07: Added dedicated validation-page subsections (Rank-Deficient Designs lm-aliasing; Intercept Inference and Probit Precision) for the 0.5.19-0.5.21 behaviour changes rather than editing existing rows, sourced directly from tests/test_upstream_regression_parity_v0521.py
- [Phase 16.2]: 16.2-08: Corrected a pre-existing stale '43 PyModel classes' count in the results skill to 44/45, confirmed via gen_stubs.py's own class count. — Pre-existing documentation bug adjacent to this plan's struct-table edits; the live .pyi already had 45 classes before this plan.
- [Phase 16.3]: 16.3-01: Post-hoc tests (tukey_hsd/pairwise_t_test/dunn_test) are long-format (values, groups) expressions, not the existing N-separate-columns ANOVA convention, to preserve real group labels in group1/group2.
- [Phase 16.3]: 16.3-01: p_adjust/ptukey/qtukey use a bare Float64 output dtype (no Struct wrapper) -- first use of this dtype shape in the codebase.
- [Phase 16.3]: 16.3-01: ptukey(qtukey(p)) round-trip test tolerance relaxed from 1e-8 to 1e-6 -- qtukey's Newton-Raphson solver converges to its own EPS=1e-4 criterion, not an implementation bug.
- [Phase 16.3]: 16.3-02: GLM intercept-inference getters mirror the 16.1 Huber convention verbatim (t_statistics/conf_interval_lower/upper, four intercept_* fields) across all 10 OLS/WLS/GLM PyModel classes; LogisticRegression reads via fitted.inner().result() since FittedLogistic wraps FittedBinomial — Ensures API consistency across the regression PyModel family and avoids local recomputation of already-populated RegressionResult fields
- [Phase 16.3]: 16.3-02: Split the regenerated _polars_statistics.pyi stub per task (splicing only the touched classes' blocks into the previously-committed stub) to keep each task commit's diff scoped to its own PyModel classes — Keeps per-task commits atomic even though scripts/gen_stubs.py regenerates the full cumulative file
- [Phase 16.3]: 16.3-03: Resumed stalled executor at Task 1 (ae59953 already committed) — re-verified its full verify/acceptance gate against HEAD before continuing; matched the plan exactly, no fix commit needed
- [Phase 16.3]: 16.3-03: PyGLMM::construct(...) centralizes random-structure validation (mutual exclusivity, no-intercept-no-slope, theta_max bounds) across all six GLMM factories instead of duplicating checks per factory
- [Phase 16.3]: 16.3-04: eb_shrink produces one struct row per input row (returns_scalar=False), unlike posthoc.rs's one-row List[Struct] pairwise tests -- every shrunken value belongs to an input row, so .over(family) shrinks per family directly.
- [Phase 16.3]: 16.3-04: Length mismatch between estimate/std_error is checked explicitly before calling upstream eb_shrink and raised as ComputeError directly, distinct from the all-NaN-rows degradation path used for EmptyInput/InsufficientData.
- [Phase 16.3]: 16.3-05: py_wls.rs's fitted field was already a concrete Option<FittedWls> (16.1-05), so WLS.augment needed no storage-type change
- [Phase 16.3]: 16.3-05: augment's tweedie dispatch sets .link_power(0.0) explicitly (log link) since TweedieRegressorBuilder's own unset-link default (canonical link, 1 - var_power) does not reproduce GammaRegressor's Cook's distance at var_power=2.0 -- the pre-existing ps.tweedie() expression is untouched
- [Phase 16.3]: 16.3-06: Confirmed anofox-regression's Augmentable impls read family/link/theta from the fitted object itself, so every PyModel .augment() describes exactly what the instance was fit with (no reconciliation logic needed, unlike ps.augment's Tweedie dispatch fix in 16.3-05)
- [Phase 16.3]: alias_tolerance shim pattern copied verbatim from 16.1-03's NegativeBinomialKwargs precedent, now applied to a 6-function OLS/WLS family — Reuse the established additive-kwargs shim pattern rather than inventing a new one
- [Phase 16.3]: 16.3-08: Ridge already stores a concrete FittedRidge (narrowed in 16.1-05), so it gets the direct fitted.model_info() getter like OLS rather than the boxed-capture field the plan assumed for ElasticNet/RLS/BLS
- [Phase 16.3]: 16.3-08: 16.3-08 is the last UPST-09-tagged plan (02-08); flipped UPST-09 to Complete in REQUIREMENTS.md
- [Phase 16.3]: 16.3-09: mkdocs docs for the 16.3 surface verified against the live package (not docstrings); fixed a pre-existing stale GLMM direct-constructor doc example (GLMM only supports the six family-factory staticmethods, not GLMM(family=...))
- [Phase 16.3]: 16.3-10: CHANGELOG [Unreleased] Dependencies section is append-only (16.2's stale 'planned for a later release' sentence preserved verbatim) -- new pin/deferral facts recorded as a trailing bullet, not an edit to that line
- [Phase 16.3]: 16.3-10: moved the ps.augment() README mention out of the pre-existing bare Diagnostics code fence into its own self-contained runnable snippet, since the verify script execs every fence containing the literal 'augment(' substring
- [Phase 16.3]: 16.3-11: All post-hoc / multiple-testing functions documented in the anova skill, not hypothesis-tests, even though dunn_test follows kruskal_wallis (owned by hypothesis-tests) -- matches the plan's routing decision; hypothesis-tests cross-references by name instead of duplicating content.
- [Phase 16.3]: 16.3-11: GLM Group 5's shared 0.8.0 surface (model_info, .augment(), intercept/CI getters) documented once as a shared-surface note instead of repeated per-class; GLMM Group 6 rewritten into a shared-structural-kwargs block plus per-family one-liners to avoid repeating the same kwarg list six times.
- [Phase 16.4]: 16.4-01: formula/terms.py's Term = Union[...] runtime alias kept as Union (not | ), since ClassA | ClassB raises TypeError on Python 3.9
- [Phase 16.4]: 16.4-01: ruff check python/ exits 0 (390 of 460 baseline findings fixed via --fix --unsafe-fixes) proven behaviour-neutral by a custom AST-equality + public-API fingerprint guard on Python 3.9 and 3.12
- [Phase 16.4]: 16.4-02: Live-probed all 21 B017/sibling sites against the real PyO3 getters before the sed rewrite (not the plan's recorded probe list verbatim) — caught that test_moments.py:91 is actually OLS().coefficients, not MomentAccumulator as its filename suggested
- [Phase 16.4]: 16.4-02: docs/assets/gen_plots.py F841/B007 fixes kept every surviving zip()/tuple-unpack partner wired exactly as before; only the unused half of each target was dropped or renamed to _name, so iteration length and rendered output stayed byte-identical
- [Phase 16.4]: 16.4-03: Fixed scripts/gen_stubs.py (bare class names, no file-wide noqa) instead of excluding the generated .pyi from ruff, per CONTEXT's generator-fix-first rule
- [Phase 16.4]: 16.4-03: Scoped ruff with pyproject.toml [tool.ruff] extend-exclude = [".planning"] (documented reason) rather than a per-file-ignore for the 2 remaining non-package findings
- [Phase 16.4]: 16.4-03: Did not add ruff format --check to CI (139/249 files would be reformatted) — reformatting is a large diff unrelated to lint, per CONTEXT rule
- [Phase 16]: 16-01: Bundled plugin tree under python/polars_statistics/_plugin/ via maturin python-source auto-include (not [tool.maturin] include globs) so files land inside the package namespace and are discoverable via polars_statistics.__file__
- [Phase 16]: 16-01: [Rule 2] Wired scripts/verify_wheel_bundling.py --drift-only into the CI lint job so stale bundled skills fail CI before release
- [Phase 17]: 17-01: check_version_alignment.py line-scans TOML/JSON/frontmatter directly (no tomllib) so the check itself runs under CI's Python 3.9 pytest jobs
- [Phase 17]: 17-01: CHANGELOG self-contradiction removed — deleted the 'planned for a later release' deferral sentence since the Added section + next bullet already document those additions as shipped
- [Phase 17]: 17-02: PR #47's predicted ci.yml conflict did not materialize — git merge-tree probe showed a clean auto-merge (exit 0); documented as a finding, not a conflict to resolve
- [Phase 17]: 17-03: PR #48 merged into GitHub main as merge commit fd52d07 (user-approved merge-commit method, --match-head-commit guard); local main synced via git merge --no-edit origin/main (not ff-only — local main carried 17-02's bookkeeping commit), no history rewrite
- [Phase 17]: 17-03: .planning/milestone.lock (transient session-lock file) ended up committed to GitHub main via 17-01/17-02's plan-metadata commits; left in place per the no-history-rewrite rule, flagged for user awareness (no secrets, just session id/pid/timestamp)
- [Phase 17]: 17-04: User declined the TestPyPI dry run (stale stored-token auth risk; production publish exercises the same 5-platform build matrix anyway). Nothing dispatched.
- [Phase 17]: 17-05: polars-statistics 0.8.0 published to production PyPI via OIDC trusted publishing (publish run 38824647551); tag + GitHub release v0.8.0 at merge commit fd52d07; post-release smoke passed on Python 3.12 and 3.9. REL-08 complete.

</details>

### Pending Todos

None yet.

### Blockers/Concerns

- None blocking.
- Phase 18–22 R validation needs a local R with the reference packages: MCS (`MCSprocedure`), psych, ppcor, afex, kSamples, twosamples, lmtest, sandwich, car and mgcv. Where upstream ships R fixtures, reuse them byte-identically (16.1-09 precedent).
- Phase 23 risk: polars 0.52 → 0.55 was not compiled offline. A Series→Column plugin-signature change would touch the 323 existing `#[polars_expr]` functions plus the Phase 21–22 additions. The fallback is to step pyo3-polars 0.26 → 0.27 → 0.28.
- Phase 19/20: upstream now drops NaN rows by default (`NaAction`). Confirm that our `null_policy` pre-processing still decides null handling, so results are unchanged.
- Accepted tech debt carried from v0.8.0:
  - On Python 3.9, `get_type_hints` narrowing (T-16.4-03).
  - `WLS.hc_inference` raises `NotImplementedError`.
  - `conda/meta.yaml` is still at 0.4.0.
  - The skill-example harness is not gated in CI.
- Docs and skills must be verified against the live runtime, not docstrings, because docstrings understate output-struct fields.

### Quick Tasks Completed

| # | Description | Date | Commit | Directory |
|---|-------------|------|--------|-----------|
| 260818-rj2 | Add Examples section to README linking runnable examples/ scripts and docs/examples cookbook (fixes #36) | 2026-08-18 | b5e8e16 | [260818-rj2-add-examples-section-to-readme-linking-r](./quick/260818-rj2-add-examples-section-to-readme-linking-r/) |
| 260819-jkj | Fix stuck v0.6.0 PyPI release — bumped python __version__ to 0.6.0, re-triggered publish | 2026-08-19 | (pending) | [260819-jkj-fix-v0.6.0-pypi-release](./quick/260819-jkj-fix-v0.6.0-pypi-release/) |
| 3 | README: Claude Code plugin badge + install section | 2026-10-09 | 060148e | — |
| 261111-lm9 | Fix GH #51: make pyo3-polars optional behind the python feature (PR #53) | 2026-11-11 | d4a5e8a | [261111-lm9-fix-gh-51-make-pyo3-polars-optional-behind-the-python-featur](./quick/261111-lm9-fix-gh-51-make-pyo3-polars-optional-behind-the-python-featur/) |
| 261111-lma | Fix GH #52: upcast numeric inputs to Float64/UInt32 in all expressions (PR #54) | 2026-11-11 | f6c5034 | [261111-lma-fix-gh-52-add-central-as-f64-as-u32-input-upcast-helpers-in](./quick/261111-lma-fix-gh-52-add-central-as-f64-as-u32-input-upcast-helpers-in/) |

### Roadmap Evolution

- v0.10.0: roadmap created 2026-11-12 with Phases 18–25. There are no insertions yet.

<details>
<summary>v0.8.0 roadmap evolution (archived)</summary>

- Phase 16.1 inserted after Phase 16: Upstream crate refresh: anofox-statistics 0.4.4 + anofox-regression 0.5.15 — bump, adapt to R-matching behaviour changes, expose new API, update stubs/docs/CHANGELOG/skills (URGENT)
- Phase 16.2 inserted after Phase 16.1: Penalized GLM + AFT survival regression from anofox-regression 0.5.16; Mann-Whitney/Wilcoxon expression estimate+CI (URGENT)
- Phase 16.3 inserted after Phase 16.2: Upstream API wave 2: anofox-statistics 0.4.7 + anofox-regression 0.5.17–0.5.21; 16.2 retargeted to bump to 0.4.7/0.5.21 (URGENT)
- Phase 16.4 inserted after Phase 16.3: Ruff cleanup + CI ruff gate (16.1 ruff criterion accepted via override)

</details>

## Deferred Items

Items acknowledged and carried forward:

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| Forecast | Evaluate exposing `anofox-forecast` capabilities (FCST-01, v2) | Deferred | 2026-08-11 |
| Upstream families | FAM-01..08: survival, ordinal/multinomial/GLS, the rms toolkit, drift, classification metrics, PCA/monitoring, CV paths, persistence. See REQUIREMENTS.md Future | Deferred | 2026-11-11 |
| Dependencies | DEP-01: faer 0.24 / statrs 0.19, once both anofox crates move to them | Deferred | 2026-11-11 |

## Session Continuity

Last session: 2026-11-12T06:37:52.000Z
Stopped at: v0.10.0 roadmap created (Phases 18–25, 18/18 requirements mapped)
Resume file: None

## Operator Next Steps

- Discuss the first phase with /gsd-discuss-phase 18, then plan it with /gsd-plan-phase 18
