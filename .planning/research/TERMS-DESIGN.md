# Term structure design (`ps.Terms`)

**Created:** 2026-12-15, v0.14.0 phase 1 (R-F10 / R-F15). This is the design spike the
roadmap asks for before the rest of the rms toolkit (R-F11 anova.rms / fastbw / effects /
nomogram, R-F12 pentrace, R-F9 validate / calibrate / bootcov).

## Problem

rms inference works on **terms**, not design columns. `rcs(age, 4)` is one term with three
columns (`age`, `age'`, `age''`), two of them nonlinear. `anova(fit)` gives one Wald chunk
test for `age` (3 df) and one `Nonlinear` sub-test (2 df). `fastbw` deletes whole terms,
`summary(fit)` contrasts a term over its inter-quartile range, `nomogram` draws one axis per
term, and `pentrace` penalises the nonlinear and interaction columns separately.

Upstream (`anofox_regression::design`) represents this with `TermMap` (term name to column
positions, per-column nonlinear flags, optional interaction record) and with `Design` /
`ModelSpec`, which build the columns and the map together. The Polars API has only a flat
list of design expressions. So the expression layer needs a way to carry the column-to-term
grouping without a Rust closure or a Python callback crossing the plugin boundary.

## Decision

The term structure is a small **Python value object** built from the existing formula
parser. It never crosses the plugin boundary as an object. Consumers receive it as plain
kwargs and rebuild `TermMap` in Rust.

```
formula string ─► FormulaParser ─► [Term]            (SimpleTerm, PolyTerm, SplineTerm, …)
                                     │
                                     ├─► expander ─► one pl.Expr per design column
                                     └─► Terms   ─► TermInfo per term:
                                                      name, kind, variables,
                                                      columns (0-based, no intercept),
                                                      column_names, nonlinear flags, options
```

- **One source of truth.** `Terms.from_formula` walks the parsed terms once and records each
  term's expressions and metadata together, so the columns a model fits and the grouping a
  test uses cannot drift apart. Every `*_formula` builder still goes through
  `expand_terms_to_expressions`, which yields the same expressions in the same order.
- **Positions exclude the intercept.** This matches `anova_table(terms=)` and the upstream
  `TermMap`. A consumer that fits with an intercept shifts the positions by one in Rust.
- **Spline knots stay data-driven per group.** A spline term expands to
  `ps.rcs(x, k).struct.field(...)`, one per column. Inside `group_by` / `over`, each group
  places its own default knots, the same way `poly()` centres per group. The struct width is
  fixed by `n_knots`, so the column count is known when the expression is built. If the data
  would give fewer knots (few distinct values), the expression raises; R would silently
  return fewer columns.
- **Explicit knots for new data.** `ps.rcs_knots` / `ps.bspline_knots` report the knots, and
  passing `knots=` reproduces the basis on new rows. This is what prediction, effects and
  nomograms need. A later phase can add `Terms.with_knots(df)`, which freezes the
  data-driven knots of a training frame into the term options.

## Minimal object (implemented now)

`polars_statistics.formula.model_terms`, exported as `ps.Terms`, `ps.TermInfo`, `ps.terms`:

| Member | Meaning |
|---|---|
| `Terms.from_formula(f)` / `ps.terms(f)` | parse; one-sided formulas (`"~ rcs(age, 4) + sex"`) allowed |
| `.response`, `.names`, `.column_names`, `.n_columns`, `.nonlinear` | structure |
| `.exprs` | design expressions aliased to `column_names` |
| `t["age"]` → `TermInfo` | `.columns`, `.nonlinear`, `.nonlinear_columns`, `.kind`, `.variables`, `.options` |
| `.anova_kwargs()` | `{"terms": [[0,1,2],[3]], "term_names": [...]}` for today's `ps.anova_table` |
| `.design(df)` | `df.select(t.exprs)` |
| `.to_dicts()` | wire format: `name, kind, variables, columns, column_names, nonlinear, interaction_of` |

Term kinds and nonlinear flags follow rms:

- `linear` (no nonlinear column);
- `rcs` / `lsp` (all columns but the first are nonlinear);
- `bs` (all columns are nonlinear: a B-spline basis has no separate linear column);
- `poly` (degrees ≥ 2 are nonlinear);
- `transform` (`I(x^2)`, its own linear term);
- `interaction` (`x1:x2`, product of plain variables).

Duplicate term names raise.

## How later phases consume it

Each consumer takes `terms=` (a `Terms`, or the list from `to_dicts()`). The Python wrapper
turns it into the kwargs `term_names: [str]`, `term_columns: [[int]]`,
`term_nonlinear: [[bool]]` and `term_interaction: [[int] | None]` (positions of the parent
terms). Rust then calls `TermMap::add_main` / `add_interaction` in order. Outputs are
list-of-struct rows, as `anova_table` returns them today.

| Phase | Consumer | Uses |
|---|---|---|
| R-F11 | `ps.wald_anova(y, *t.exprs, terms=t)` (anova.rms) | per term: chunk test over `columns`; `Nonlinear` row over `nonlinear_columns`; `TOTAL NONLINEAR`, `TOTAL INTERACTION` over the union |
| R-F11 | `ps.fastbw(..., terms=t)` | deletes whole terms (`columns` blocks), reports names |
| R-F11 | effects / contrasts (`ModelSpec::summary`) | needs `kind`, `options["knots"]` and the variables to rebuild a term's columns at two settings. **Requires frozen knots** (`with_knots`) |
| R-F11 | `ps.nomogram` | one axis per term; spline terms evaluated on a grid through the same basis with frozen knots |
| R-F12 | `ps.pentrace(..., terms=t)` | penalty factors per column: `simple` (linear), `nonlinear` (`nonlinear` flags), `interaction` (`kind == "interaction"`) |
| R-F9 | `validate` / `calibrate` / `bootcov` | refit per resample with the same `exprs`. Knots stay fixed at the full-data knots (rms behaviour), so they pass frozen `knots=` |

## Deferred (explicitly out of this phase)

- **Restricted interactions** `rcs(x, 4) %ia% rcs(z, 3)` and spline-by-variable interactions
  `rcs(x, 4):z`. The parser rejects a spline term combined with `:` / `*` with a clear error.
  Upstream `restricted_interaction` / `Design::add_restricted_interaction` covers both. They
  arrive with R-F11 as a new `InteractionTerm` variant whose `TermInfo.interaction_of` holds
  the parent terms.
- **Categorical terms** `cat(x)` / factor dummies. These arrive with effects (R-F11), which
  need a reference level.
- **`Terms.with_knots(df)`**: freezing data-driven knots into options, for predict, effects,
  nomogram and validate.
- **A Rust-side `Terms` pyclass.** Not needed while every consumer is an expression taking
  kwargs. Reconsider if a PyModel (e.g. a future `Lrm` class) wants to own its terms.
