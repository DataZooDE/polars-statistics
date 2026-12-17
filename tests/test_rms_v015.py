"""v0.15.0 rms toolkit, phase 2a: Wald chunk tests per term (``wald_anova``, as
``rms::anova``), fast backward step-down (``fastbw``, as ``rms::fastbw``), and
the formula terms they need (spline interactions, ``%ia%``, ``cat()``).

References are the byte-identical, sha256-pinned anofox-regression v0.12.2
fixtures ``anova_validation.rs`` (``generate_anova_validation.R``: rms 8.1.1
``anova`` of ``ols`` / ``lrm`` fits with spline interactions) and
``fastbw_validation.rs`` (``generate_fastbw_validation.R``: ``fastbw`` of an
``lrm`` and an ``ols`` fit, several rules).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

from tests.fixtures import rs_fixture as rs

FILES = [
    "tests/fixtures/anova_validation.rs",
    "tests/fixtures/fastbw_validation.rs",
    "tests/r_scripts/generate_anova_validation.R",
    "tests/r_scripts/generate_fastbw_validation.R",
]

AN = rs.load("anova_validation.rs")
BW = rs.load("fastbw_validation.rs")

# rms orders a design as main effects, then interactions; these formulas list
# the terms in that order so the fixture's coefficients apply as they are.
F_M1 = "y ~ rcs(x1, 4) + x3 + rcs(x2, 3) + x4 + rcs(x1, 4):x3"
F_M3 = "y ~ rcs(x1, 4) + rcs(x2, 3) + x3 + x4 + rcs(x1, 4):rcs(x2, 3) + rcs(x1, 4):x3"
F_M4 = "y ~ rcs(x1, 4) + rcs(x2, 3) + rcs(x1, 4) %ia% rcs(x2, 3)"
F_BW = "y ~ rcs(x1, 4) + x2 + x3 + x4 + x5 + cat(g, c(1, 2, 3))"
BW_TERMS = ["x1", "x2", "x3", "x4", "x5", "g"]


def _close(got, want, tol, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    assert np.all(np.abs(got - want) <= tol * (1.0 + np.abs(want))), (what, got, want)


def _p_close(got, want, what=""):
    # statrs' upper tails agree to ~1e-6 relative for tiny p-values.
    for g, w in zip(got, want):
        assert abs(g - w) <= 1e-5 * w + 1e-15, (what, g, w)


def _square(flat):
    k = int(round(math.sqrt(len(flat))))
    return np.asarray(flat, dtype=float).reshape(k, k)


def _data(binary=False):
    y = AN["YB"] if binary else AN["Y"]
    return pl.DataFrame({"x1": AN["X1"], "x2": AN["X2"], "x3": AN["X3"], "x4": AN["X4"], "y": y})


@pytest.mark.parametrize("name", FILES)
def test_fixtures_are_pinned(name):
    assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name]


# ---------------------------------------------------------------------------
# Formula terms: spline interactions, %ia%, cat()
# ---------------------------------------------------------------------------


def test_spline_interaction_columns_follow_term_map_order():
    t = ps.terms("y ~ rcs(x1, 4) * x3")
    assert t.names == ["x1", "x3", "x1:x3"]
    assert t["x1:x3"].column_names == ("x1:x3", "x1':x3", "x1'':x3")
    assert t["x1:x3"].nonlinear == (False, True, True)
    assert t["x1:x3"].interaction_of == ("x1", "x3")
    # full tensor product: first factor fastest
    t = ps.terms("y ~ rcs(a, 3) * rcs(b, 3)")
    assert t["a:b"].column_names == ("a:b", "a':b", "a:b'", "a':b'")
    # %ia%: no doubly nonlinear columns (rms)
    t = ps.terms("y ~ rcs(x1, 4) + rcs(x2, 3) + rcs(x1, 4) %ia% rcs(x2, 3)")
    ia = t["x1 %ia% x2"]
    assert ia.restricted and ia.column_names == ("x1:x2", "x1:x2'", "x1':x2", "x1'':x2")


def test_categorical_term_and_duplicates():
    t = ps.terms("y ~ cat(g, c(1, 2, 3)) + x + cat(s, c('f', 'm')):x")
    assert t["g"].kind == "categorical" and t["g"].column_names == ("g=2", "g=3")
    assert t["g"].options == {"levels": [1.0, 2.0, 3.0]}
    df = pl.DataFrame({"g": [1, 2, 3, None], "x": [1.0, 2.0, 3.0, 4.0], "s": ["f", "m", "m", "f"]})
    d = t.design(df)
    assert d["g=2"].to_list() == [0.0, 1.0, 0.0, None]
    assert d["s=m:x"].to_list() == [0.0, 2.0, 3.0, 0.0]
    # R keeps a repeated term once
    assert ps.terms("y ~ rcs(x1, 4) * x3 + rcs(x1, 4) * x2").names == [
        "x1",
        "x3",
        "x1:x3",
        "x2",
        "x1:x2",
    ]


def test_poly_factor_and_empty_terms():
    t = ps.terms("y ~ poly(x, 2) * z +  + w")
    assert t.names == ["x", "z", "x:z", "w"]
    assert t["x:z"].nonlinear == (False, True)


@pytest.mark.parametrize(
    "bad",
    [
        "y ~ cat(1, c(1, 2))",
        "y ~ cat(g, 3)",
        "y ~ cat(g, c(a, b))",
        "y ~ cat(g, c(1, 1))",
        "y ~ cat(g)",
        "y ~ cat(g, c(1))",
        "y ~ cat(g, c(1, 'a'))",
        "y ~ rcs(x, 4) * z * w",
        "y ~ rcs(x, 4):z*w",
        "y ~ x %ia% z",
        "y ~ I(x^2):rcs(z, 3)",
    ],
)
def test_formula_term_errors(bad):
    with pytest.raises(ValueError):
        ps.terms(bad)


@pytest.mark.parametrize(
    ("formula", "match"),
    [
        ("y ~ rcs(x, 4) + z + x:z", "same terms"),
        ("y ~ z + rcs(x, 4):z", "not in the model"),
        ("y ~ a * b * c", "two-way"),
    ],
)
def test_rms_kwargs_rejects_unsupported_interactions(formula, match):
    with pytest.raises(ValueError, match=match):
        ps.terms(formula).rms_kwargs()


# ---------------------------------------------------------------------------
# wald_anova from a fit's coefficients (rms anova on R's beta / vcov)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "formula"), [("M1", F_M1), ("M2", F_M1), ("M3", F_M3), ("M4", F_M4)]
)
def test_wald_anova_from_fit_matches_rms(model, formula):
    beta = AN[f"BETA_{model}"]
    vcov = _square(AN[f"VCOV_{model}"])
    a = ps.wald_anova_from_fit(beta, vcov, formula, n_intercepts=0)
    assert a["label"].to_list() == list(AN[f"LABELS_{model}"])
    assert a["df"].to_list() == [int(d) for d in AN[f"DF_{model}"]]
    _close(a["chi_square"], AN[f"CHISQ_{model}"], 1e-9, model)
    _p_close(a["p_value"].to_list(), AN[f"P_{model}"], model)
    assert a["f_statistic"].null_count() == a.height


def test_wald_anova_from_fit_f_tests_and_ss_match_rms_ols():
    a = ps.wald_anova_from_fit(
        AN["BETA_M1"],
        _square(AN["VCOV_M1"]),
        F_M1,
        n_intercepts=0,
        df_residual=AN["DFE_M1"],
        sigma2=AN["SIGMA2_M1"],
    )
    rows = a.filter(pl.col("kind") != "error")
    _close(rows["f_statistic"], AN["F_M1"], 1e-9, "F")
    _p_close(rows["p_value"].to_list(), AN["FP_M1"], "F p")
    # SS_M1 = the partial SS of every row, then the error SS
    _close(rows["partial_ss"], AN["SS_M1"][:-1], 1e-9, "SS")
    err = a.filter(pl.col("kind") == "error")
    assert err["df"].to_list() == [int(AN["DFE_M1"])]
    _close(err["partial_ss"], AN["SS_M1"][-1:], 1e-12, "SSE")


def test_wald_anova_from_fit_is_independent_of_formula_order():
    # the same model with the interaction between the main effects
    natural = "y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4"
    t_r, t_nat = ps.terms(F_M1), ps.terms(natural)
    order = [t_r.column_names.index(c) for c in t_nat.column_names]
    beta = np.asarray(AN["BETA_M1"])[order]
    vcov = _square(AN["VCOV_M1"])[np.ix_(order, order)]
    a = ps.wald_anova_from_fit(beta, vcov, natural, n_intercepts=0)
    assert a["label"].to_list() == list(AN["LABELS_M1"])
    _close(a["chi_square"], AN["CHISQ_M1"], 1e-9)
    assert a["term"].to_list()[:2] == ["x1", "x1"]
    assert "x1:x3" in a["term"].to_list()


def test_wald_anova_from_fit_drops_intercepts_and_validates():
    beta = [0.5, *AN["BETA_M4"]]
    v = _square(AN["VCOV_M4"])
    vcov = np.zeros((len(beta), len(beta)))
    vcov[0, 0] = 1.0
    vcov[1:, 1:] = v
    a = ps.wald_anova_from_fit(beta, vcov, F_M4)
    _close(a["chi_square"], AN["CHISQ_M4"], 1e-9)
    with pytest.raises(ValueError, match="9 design columns, but the coefficients have 8"):
        ps.wald_anova_from_fit(AN["BETA_M4"][:-1], v[:-1, :-1], F_M4, n_intercepts=0)
    with pytest.raises(ValueError):
        ps.wald_anova_from_fit(AN["BETA_M4"], v, F_M4, n_intercepts=0, df_residual=0)


# ---------------------------------------------------------------------------
# wald_anova expression: fits on the fixture's data
# ---------------------------------------------------------------------------


def _expr_rows(df, formula, **kw):
    out = df.select(ps.wald_anova(formula, **kw).alias("a"))["a"][0]
    return out


@pytest.mark.parametrize(
    ("model", "formula", "binary"),
    [
        ("M1", "y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4", False),
        ("M3", "y ~ rcs(x1, 4) * rcs(x2, 3) + rcs(x1, 4) * x3 + x4", False),
        ("M4", F_M4, False),
    ],
)
def test_wald_anova_expression_matches_rms_ols(model, formula, binary):
    a = _expr_rows(_data(binary), formula, test="Chisq")
    assert a["label"] == list(AN[f"LABELS_{model}"])
    _close(a["chi_square"], AN[f"CHISQ_{model}"], 1e-7, model)
    assert a["n_observations"] == 300


def test_wald_anova_expression_ols_f_tests():
    a = _expr_rows(_data(), "y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4")
    _close(a["f_statistic"], AN["F_M1"], 1e-7, "F")
    _close(a["partial_ss"], AN["SS_M1"][:-1], 1e-7, "SS")
    assert a["df_residual"] == AN["DFE_M1"]
    _close([a["error_ms"]], [AN["SIGMA2_M1"]], 1e-9)
    _close([a["error_ss"]], AN["SS_M1"][-1:], 1e-9)


def test_wald_anova_expression_matches_rms_lrm():
    a = _expr_rows(_data(binary=True), "y ~ rcs(x1, 4) * x3 + rcs(x2, 3) + x4", model="logistic")
    assert a["label"] == list(AN["LABELS_M2"])
    _close(a["chi_square"], AN["CHISQ_M2"], 1e-5, "lrm")
    assert all(f is None for f in a["f_statistic"])
    assert a["df_residual"] is None and a["error_ss"] is None


def test_wald_anova_expression_per_group_and_errors():
    df = pl.concat([_data().with_columns(g=pl.lit("a")), _data().with_columns(g=pl.lit("b"))])
    out = df.group_by("g").agg(ps.wald_anova(F_M4).alias("a")).sort("g")
    assert out["a"].struct.field("n_observations").to_list() == [300, 300]
    with pytest.raises(ValueError, match="response"):
        ps.wald_anova("~ rcs(x1, 4)")
    with pytest.raises(ValueError):
        ps.wald_anova(F_M4, model="poisson")  # type: ignore[arg-type]
    with pytest.raises(pl.exceptions.ComputeError):
        _data().select(ps.wald_anova(F_M4, model="logistic"))  # y is not 0 / 1


# ---------------------------------------------------------------------------
# fastbw
# ---------------------------------------------------------------------------

BW_CASES = [
    # (fixture id, coef/vcov prefix, stride, kwargs)
    ("AIC_RESIDUAL", "", 7, {"rule": "aic", "type": "residual"}),
    ("AIC_INDIVIDUAL", "", 7, {"rule": "aic", "type": "individual"}),
    ("P_RESIDUAL", "", 7, {"rule": "p", "type": "residual"}),
    ("P_INDIVIDUAL", "", 7, {"rule": "p", "type": "individual"}),
    ("P20_RESIDUAL", "", 7, {"rule": "p", "sls": 0.2}),
    ("AICS2_LOGN_INDIVIDUAL", "", 7, {"type": "individual", "aics": 2, "k_aic": math.log(300)}),
    ("OLS_AIC_RESIDUAL", "OLS_", 8, {}),
    ("OLS_P_INDIVIDUAL", "OLS_", 8, {"rule": "p", "type": "individual", "sls": 0.1}),
]


@pytest.mark.parametrize(("case", "prefix", "stride", "kw"), BW_CASES)
def test_fastbw_from_fit_matches_rms(case, prefix, stride, kw):
    beta = BW[f"{prefix}COEF"]
    vcov = _square(BW[f"{prefix}VCOV"])
    out = ps.fastbw_from_fit(beta, vcov, F_BW, **kw)
    deleted = [BW_TERMS[i] for i in BW[f"{case}_DELETED"]]
    assert out["deleted"]["term"].to_list() == deleted
    want = np.asarray(BW[f"{case}_RESULT"]).reshape(-1, stride)[:, :7]
    got = (
        out["deleted"]
        .select(
            "chi_square",
            "df",
            "p_value",
            "residual_chi_square",
            "residual_df",
            "residual_p_value",
            "aic",
        )
        .to_numpy()
    )
    _close(got, want, 1e-9, case)
    _close(out["coefficients"], BW[f"{case}_COEF"], 1e-9, case)
    assert out["kept"] == [t for t in BW_TERMS if t not in deleted]
    kept = list(BW[f"{case}_KEPT"])
    var = np.asarray(BW[f"{case}_VAR"]).reshape(len(kept), len(kept))
    full = np.zeros((len(beta), len(beta)))
    full[np.ix_(kept, kept)] = var
    _close(out["vcov"], full, 1e-9, case)


def test_fastbw_expression_runs_per_group_and_deletes_noise():
    rng = np.random.default_rng(7)
    n = 400
    df = pl.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "g": rng.integers(1, 4, n),
        }
    ).with_columns(
        y=2 * pl.col("x1") + pl.col("x1") ** 2 - pl.col("x2") + pl.Series(rng.normal(size=n))
    )
    f = "y ~ rcs(x1, 4) + x2 + noise + cat(g, c(1, 2, 3))"
    bw = df.select(ps.fastbw(f).alias("bw"))["bw"][0]
    assert set(bw["kept"]) >= {"x1", "x2"}
    assert "noise" in bw["deleted"]
    assert len(bw["coefficients"]) == 1 + ps.terms(f).n_columns
    # the expression equals fastbw_from_fit on the same OLS fit
    t = ps.terms(f)
    X = t.design(df).to_numpy()
    m = ps.OLS().fit(X, df["y"].to_numpy())
    ref = ps.fastbw_from_fit([m.intercept, *m.coefficients], m.vcov(), t)
    assert ref["deleted"]["term"].to_list() == bw["deleted"]
    _close(bw["coefficients"], ref["coefficients"], 1e-8)
    yb = (df["y"] > df["y"].median()).cast(pl.Float64)
    lb = df.with_columns(y=yb).select(ps.fastbw(f, model="logistic", rule="p").alias("bw"))
    assert lb["bw"][0]["n_observations"] == n


def test_argument_errors():
    with pytest.raises(TypeError):
        ps.wald_anova(42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ps.wald_anova(F_M4, test="G")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ps.fastbw(F_BW, aics=float("nan"))
    with pytest.raises(ValueError):
        ps.wald_anova_from_fit(AN["BETA_M4"], _square(AN["VCOV_M4"]), F_M4, n_intercepts=-1)


def test_fastbw_errors():
    v = _square(BW["VCOV"])
    with pytest.raises(ValueError):
        ps.fastbw_from_fit(BW["COEF"], v, F_BW, rule="bic")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ps.fastbw_from_fit(BW["COEF"], v, F_BW, type="forward")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ps.fastbw_from_fit(BW["COEF"], v, F_BW, sls=0.0)
    with pytest.raises(ValueError):
        ps.fastbw_from_fit(BW["COEF"], v, F_BW, n_intercepts=20)
    with pytest.raises(ValueError):
        ps.fastbw(F_BW, k_aic=0.0)
