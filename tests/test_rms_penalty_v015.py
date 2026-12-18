"""v0.15.0 rms toolkit, phase 2c: penalized models with rms's term-aware
penalty (``rms_penalized``, as ``ols(penalty =)`` / ``lrm(penalty =)``) and
``pentrace``.

Reference: the byte-identical, sha256-pinned anofox-regression v0.12.2
fixture ``pentrace_validation.rs`` (``generate_pentrace_validation.R``: rms
8.1.1 ``Penalty.matrix``, ``lrm`` / ``ols`` with ``penalty = list(simple = 1,
nonlinear = 4, interaction = 2, nonlinear.interaction = 8)``, the sandwich
``var.adj``, and ``pentrace`` over a two-way grid and a uniform grid). The
fixture holds R's design matrix; the raw ``x1``, ``x2`` and ``g`` are read back
from it.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

from tests.fixtures import rs_fixture as rs

FILES = [
    "tests/fixtures/pentrace_validation.rs",
    "tests/r_scripts/generate_pentrace_validation.R",
]

PT = rs.load("pentrace_validation.rs")
X = np.asarray(PT["X"]).reshape(-1, 9)  # R's design, one row per observation
PEN = {"simple": 1.0, "nonlinear": 4.0, "interaction": 2.0, "nonlinear_interaction": 8.0}

# rms orders the design as main effects, then the interaction
F = "y ~ rcs(x1, 4) + x2 + cat(g, c('a', 'b', 'c')) + rcs(x1, 4):x2"
F_OLS = F.replace("y ~", "y_c ~")
TERM_COLUMNS = {"x1": [0, 1, 2], "x2": [3], "g": [4, 5], "x1:x2": [6, 7, 8]}


def _close(got, want, tol, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    assert np.all(np.abs(got - want) <= tol * (1.0 + np.abs(want))), (what, got, want)


@pytest.fixture(scope="module")
def data():
    g = np.where(X[:, 4] == 1, "b", np.where(X[:, 5] == 1, "c", "a"))
    return pl.DataFrame({"x1": X[:, 0], "x2": X[:, 3], "g": g, "y": PT["Y"], "y_c": PT["Y_C"]})


def _one(df, expr):
    return df.select(expr.alias("r"))["r"][0]


@pytest.mark.parametrize("name", FILES)
def test_fixtures_are_pinned(name):
    assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name]


def test_design_matches_r(data):
    _close(ps.terms(F).design(data).to_numpy(), X, 1e-12, "design")


def test_rms_penalized_lrm_matches_rms(data):
    m = _one(data, ps.rms_penalized(F, model="logistic", **PEN))
    _close(m["coefficients"], PT["PEN_COEF"], 1e-6, "coef")
    _close(m["se"], np.sqrt(np.diag(np.asarray(PT["PEN_VAR"]).reshape(10, 10))), 1e-6, "se")
    _close(
        m["se_sandwich"],
        np.sqrt(np.diag(np.asarray(PT["PEN_SANDWICH"]).reshape(10, 10))),
        1e-6,
        "sandwich",
    )
    lr, df = PT["PEN_LR_DF"]
    _close([m["lr_chi_square"], m["effective_df"]], [lr, df], 1e-6, "LR / df")
    assert m["term"] == ["x1", "x2", "g", "x1:x2"]
    edf = np.asarray(PT["PEN_EFFECTIVE_DF"])
    want = [edf[TERM_COLUMNS[t]].sum() for t in m["term"]]
    _close(m["effective_df_term"], want, 1e-6, "df by term")
    _close([m["aic"]], [lr - 2 * df], 1e-6)
    assert m["r_squared"] is None and m["sigma"] is None


def test_rms_penalized_ols_matches_rms(data):
    m = _one(data, ps.rms_penalized(F_OLS, **PEN))
    _close(m["coefficients"], PT["OLS_COEF"], 1e-9, "coef")
    _close(m["se"], np.sqrt(np.diag(np.asarray(PT["OLS_VAR"]).reshape(10, 10))), 1e-9, "se")
    _close(
        m["se_sandwich"],
        np.sqrt(np.diag(np.asarray(PT["OLS_SANDWICH"]).reshape(10, 10))),
        1e-9,
        "sandwich",
    )
    lr, df, r2, sigma = PT["OLS_STATS"]
    _close([m["lr_chi_square"], m["effective_df"]], [lr, df], 1e-9, "LR / df")
    _close([m["r_squared"], m["sigma"]], [r2, sigma], 1e-9, "R2 / sigma")
    edf = np.asarray(PT["OLS_EFFECTIVE_DF"])[1:]  # without the intercept
    want = [edf[TERM_COLUMNS[t]].sum() for t in m["term"]]
    _close(m["effective_df_term"], want, 1e-9, "df by term")


def test_rms_penalized_is_independent_of_formula_order(data):
    natural = "y_c ~ rcs(x1, 4) * x2 + cat(g, c('a', 'b', 'c'))"
    a = _one(data, ps.rms_penalized(F_OLS, **PEN))
    b = _one(data, ps.rms_penalized(natural, **PEN))
    t_r, t_n = ps.terms(F_OLS), ps.terms(natural)
    order = [0] + [1 + t_r.column_names.index(c) for c in t_n.column_names]
    _close(b["coefficients"], np.asarray(a["coefficients"])[order], 1e-10)
    _close(a["effective_df"], b["effective_df"], 1e-10)


def test_zero_penalty_is_the_ordinary_fit(data):
    m = _one(data, ps.rms_penalized(F_OLS))
    ols = _one(data, ps.ols_formula(F_OLS))
    _close(m["coefficients"][1:], ols["coefficients"], 1e-8)
    _close([m["effective_df"]], [9.0], 1e-8)


def _stats(t, keys):
    return np.column_stack([t[k] for k in keys])


def test_pentrace_lrm_matches_rms(data):
    t = _one(data, ps.pentrace(F, [0, 2], nonlinear=[0, 4, 16], model="logistic"))
    pen = np.asarray(PT["TRACE_PENALTY"]).reshape(-1, 2)
    _close(_stats(t, ["simple", "nonlinear"]), pen, 1e-12, "grid")
    _close(
        _stats(t, ["df", "aic", "bic", "aic_c"]),
        np.asarray(PT["TRACE_STATS"]).reshape(-1, 4),
        1e-6,
        "stats",
    )
    best = t["best"]
    assert [t["simple"][best], t["nonlinear"][best]] == list(PT["TRACE_BEST"])
    # unset components fall back: interaction = nonlinear
    assert t["interaction"] == t["nonlinear"]
    u = _one(data, ps.pentrace(F, [0, 0.5, 1, 2, 4, 8], model="logistic"))
    want = np.asarray(PT["UNIFORM_STATS"]).reshape(-1, 5)
    _close(u["simple"], want[:, 0], 1e-12)
    _close(_stats(u, ["df", "aic", "bic", "aic_c"]), want[:, 1:], 1e-6, "uniform")
    assert u["simple"][u["best"]] == PT["UNIFORM_BEST"][0]
    m = _one(data, ps.rms_penalized(F, model="logistic", simple=2.0))
    _close(u["best_coefficients"], m["coefficients"], 1e-8)


def test_pentrace_ols_matches_rms(data):
    t = _one(data, ps.pentrace(F_OLS, [0, 2], nonlinear=[0, 4, 16]))
    _close(
        _stats(t, ["df", "aic", "bic", "aic_c"]),
        np.asarray(PT["OLS_TRACE_STATS"]).reshape(-1, 4),
        1e-9,
        "ols stats",
    )
    best = t["best"]
    assert [t["simple"][best], t["nonlinear"][best]] == list(PT["OLS_TRACE_BEST"])
    aic = _one(data, ps.pentrace(F_OLS, [0, 2], nonlinear=[0, 4, 16], criterion="aic"))
    assert aic["best"] == int(np.argmax(aic["aic"]))
    bic = _one(data, ps.pentrace(F_OLS, 1.0, criterion="bic"))
    assert bic["simple"] == [1.0] and bic["best"] == 0


def test_penalty_per_group(data):
    df = pl.concat([data.with_columns(s=pl.lit("a")), data.with_columns(s=pl.lit("b"))])
    out = df.group_by("s").agg(ps.rms_penalized(F_OLS, simple=1.0).alias("m")).sort("s")
    c = out["m"].struct.field("coefficients").to_list()
    _close(c[0], c[1], 1e-12)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ps.rms_penalized(F, simple=-1),
        lambda: ps.rms_penalized(F, nonlinear=float("inf")),
        lambda: ps.rms_penalized(F, model="probit"),  # type: ignore[arg-type]
        lambda: ps.pentrace(F, []),
        lambda: ps.pentrace(F, [0, -1]),
        lambda: ps.pentrace(F, [0, 1], criterion="gcv"),  # type: ignore[arg-type]
        lambda: ps.rms_penalized("~ x1"),
    ],
)
def test_penalty_argument_errors(build):
    with pytest.raises(ValueError):
        build()


def test_logistic_needs_binary_response(data):
    with pytest.raises(pl.exceptions.ComputeError):
        data.select(ps.rms_penalized(F_OLS, model="logistic"))
