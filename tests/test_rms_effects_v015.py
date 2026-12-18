"""v0.15.0 rms toolkit, phase 2b: effects of a fitted model — ``rms_summary``
(``summary.rms``), ``rms_contrast`` (``contrast.rms``), ``rms_predict``
(``Predict``) — and ``Terms.with_knots``.

References are the byte-identical, sha256-pinned anofox-regression v0.12.2
fixtures ``effects_validation.rs`` (``generate_effects_validation.R``: rms
8.1.1 ``datadist``, ``summary``, ``contrast`` and ``Predict`` of ``ols`` /
``lrm`` fits with ``rcs() * x2``, ``lsp()``, a factor and ``%ia%``) and
``simultaneous_validation.rs`` (``Predict(conf.type = "simultaneous")``).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

from tests.fixtures import rs_fixture as rs

FILES = [
    "tests/fixtures/effects_validation.rs",
    "tests/fixtures/simultaneous_validation.rs",
    "tests/r_scripts/generate_effects_validation.R",
    "tests/r_scripts/generate_simultaneous_validation.R",
]

EF = rs.load("effects_validation.rs")
SIM = rs.load("simultaneous_validation.rs")

G = "cat(g, c(1, 2, 3))"
FORMULAS = {
    "OLS": f"yc ~ rcs(x1, 4) * x2 + {G}",
    "LRM": f"yb ~ rcs(x1, 4) * x2 + {G}",
    "LSP": f"yc ~ rcs(x1, 4) + lsp(x2, c(3, 6)) + {G}",
    "IA": f"yc ~ rcs(x1, 4) + rcs(x2, 3) + {G} + rcs(x1, 4) %ia% rcs(x2, 3)",
}


def _close(got, want, tol, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    assert np.all(np.abs(got - want) <= tol * (1.0 + np.abs(want))), (what, got, want)


@pytest.fixture(scope="module")
def data():
    return pl.DataFrame(
        {"x1": EF["X1"], "x2": EF["X2"], "g": EF["G"], "yc": EF["YC"], "yb": EF["YB"]}
    )


def _tol(case):
    return 1e-5 if case == "LRM" else 1e-7


def _one(df, expr):
    return df.select(expr.alias("r"))["r"][0]


@pytest.mark.parametrize("name", FILES)
def test_fixtures_are_pinned(name):
    assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name]


# ---------------------------------------------------------------------------
# summary.rms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["OLS", "LRM", "LSP", "IA"])
def test_rms_summary_matches_rms(data, case):
    model = "logistic" if case == "LRM" else "ols"
    s = _one(data, ps.rms_summary(FORMULAS[case], model=model))
    want = np.asarray(EF[f"{case}_SUMMARY"]).reshape(-1, 7)  # Low High Diff. Effect S.E. Lo Up
    assert s["predictor"] == ["x1", "x2", "g", "g"]
    assert s["n_observations"] == 300
    numeric = [0, 1]
    _close([s["low"][i] for i in numeric], want[numeric, 0], 1e-12, "low")
    _close([s["high"][i] for i in numeric], want[numeric, 1], 1e-12, "high")
    _close([s["diff"][i] for i in numeric], want[numeric, 2], 1e-12, "diff")
    _close(s["effect"], want[:, 3], _tol(case), "effect")
    _close(s["se"], want[:, 4], _tol(case), "se")
    _close(s["lower"], want[:, 5], _tol(case), "lower")
    _close(s["upper"], want[:, 6], _tol(case), "upper")
    # categorical rows: each level against the mode (2), as "g - 1:2", "g - 3:2"
    assert s["low_level"][2:] == ["2", "2"] and s["high_level"][2:] == ["1", "3"]
    assert s["low"][2] is None and s["low_level"][0] is None
    if case == "LRM":
        odds = np.asarray(EF["LRM_OR"]).reshape(-1, 3)
        _close(s["ratio"], odds[:, 0], 1e-5, "OR")
        _close(s["ratio_lower"], odds[:, 1], 1e-5, "OR lower")
        _close(s["ratio_upper"], odds[:, 2], 1e-5, "OR upper")
    else:
        assert all(r is None for r in s["ratio"])


# ---------------------------------------------------------------------------
# contrast.rms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["OLS", "LRM"])
def test_rms_contrast_matches_rms(data, case):
    model = "logistic" if case == "LRM" else "ols"
    f = FORMULAS[case]
    c = _one(data, ps.rms_contrast(f, {"x1": 60, "x2": 2}, {"x1": 45, "x2": 2}, model=model))
    est, se, lo, hi, stat, p = EF[f"{case}_CONTRAST"]
    _close([c["estimate"], c["se"], c["lower"], c["upper"]], [est, se, lo, hi], _tol(case))
    _close([c["statistic"]], [stat], 1e-5)
    _close([c["p_value"]], [p], 1e-4)
    d = _one(
        data,
        ps.rms_contrast(
            f,
            {"x1": 60, "x2": 8},
            {"x1": 45, "x2": 8},
            a2={"x1": 60, "x2": 2},
            b2={"x1": 45, "x2": 2},
            model=model,
        ),
    )
    est, se, lo, hi, p = EF[f"{case}_DOUBLE"]
    _close([d["estimate"], d["se"], d["lower"], d["upper"]], [est, se, lo, hi], _tol(case))
    _close([d["p_value"]], [p], 1e-4)
    g = _one(data, ps.rms_contrast(f, {"g": 3}, {"g": 2}, model=model))
    est, se, lo, hi, p = EF[f"{case}_CONTRAST_G"]
    _close([g["estimate"], g["se"], g["lower"], g["upper"]], [est, se, lo, hi], _tol(case))
    _close([g["p_value"]], [p], 1e-4)


@pytest.mark.parametrize("case", ["LSP", "IA"])
def test_rms_contrast_lsp_and_ia(data, case):
    c = _one(data, ps.rms_contrast(FORMULAS[case], {"x1": 60, "x2": 7}, {"x1": 45, "x2": 2}))
    _close([c["estimate"], c["se"], c["lower"], c["upper"]], EF[f"{case}_CONTRAST"], 1e-7)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "var"), [("OLS", "x1"), ("LRM", "x1"), ("LSP", "x2"), ("IA", "x2")]
)
def test_rms_predict_matches_rms(data, case, var):
    model = "logistic" if case == "LRM" else "ols"
    p = _one(data, ps.rms_predict(FORMULAS[case], var, model=model))
    key = var.upper()
    _close(p["value"], EF[f"{case}_PRED_{key}"], 1e-10, "grid")
    _close(p["estimate"], EF[f"{case}_PRED_YHAT"], _tol(case), "yhat")
    _close(p["lower"], EF[f"{case}_PRED_LOWER"], _tol(case), "lower")
    _close(p["upper"], EF[f"{case}_PRED_UPPER"], _tol(case), "upper")
    assert all(lv is None for lv in p["level"])


def test_rms_predict_categorical_values_and_simultaneous(data):
    f = FORMULAS["OLS"]
    p = _one(data, ps.rms_predict(f, "g"))
    assert p["level"] == ["1", "2", "3"] and p["value"] == [0.0, 1.0, 2.0]
    q = _one(data, ps.rms_predict(f, "g", values=[3, 1]))
    assert q["level"] == ["3", "1"]
    _close(q["estimate"], [p["estimate"][2], p["estimate"][0]], 1e-12)
    s = _one(data, ps.rms_predict(f, "x1", values=[40, 50, 60], simultaneous=True))
    pw = _one(data, ps.rms_predict(f, "x1", values=[40, 50, 60]))
    assert s["critical"] > pw["critical"] > 1.9
    _close(s["estimate"], pw["estimate"], 1e-12)
    assert all(a < b for a, b in zip(s["lower"], pw["lower"]))


def test_rms_predict_simultaneous_critical_matches_mvtnorm():
    # SIM's lrm(yb ~ rcs(age, 4) + sex) has no response in the fixture; its
    # critical value only depends on the band's correlation, so refit a model
    # with the same design on a synthetic response and compare the critical
    # value against R's (tight mvtnorm) to the fixture's tolerance.
    rng = np.random.default_rng(3)
    age, sex = np.asarray(SIM["AGE"]), np.asarray(SIM["SEX"])
    df = pl.DataFrame({"age": age, "sex": sex})
    y = rng.random(len(age)) < 1 / (1 + np.exp(-(-3 + 0.05 * age + 0.5 * sex)))
    df = df.with_columns(yb=pl.Series(y.astype(float)))
    p = _one(
        df,
        ps.rms_predict(
            "yb ~ rcs(age, 4) + sex",
            "age",
            values=SIM["LRM_GRID"],
            model="logistic",
            simultaneous=True,
        ),
    )
    # different coefficients, same correlation structure up to the fit: the
    # critical value lands close to R's
    assert abs(p["critical"] - SIM["LRM_CRIT"][1]) < 0.02


# ---------------------------------------------------------------------------
# with_knots, groups, errors
# ---------------------------------------------------------------------------


def test_with_knots_freezes_training_knots(data):
    t = ps.terms(FORMULAS["OLS"]).with_knots(data)
    _close(t["x1"].options["knots"], EF["OLS_KNOTS"], 1e-12)
    # the same summary with frozen knots
    a = _one(data, ps.rms_summary(t))
    b = _one(data, ps.rms_summary(FORMULAS["OLS"]))
    _close(a["effect"], b["effect"], 1e-12)
    # frozen knots reproduce the training basis on new rows
    new = data.head(4)
    _close(t.design(new).to_numpy(), t.design(data).head(4).to_numpy(), 1e-12)
    assert ps.terms("y ~ x").with_knots(data).names == ["x"]


def test_string_levels_and_bspline_knots(data):
    df = data.with_columns(
        site=pl.col("g").replace_strict({1: "north", 2: "east", 3: "west"}, return_dtype=pl.String)
    )
    f = "yc ~ rcs(x1, 4) + x2 + cat(site, c('north', 'east', 'west'))"
    by_code = _one(data, ps.rms_contrast(f"yc ~ rcs(x1, 4) + x2 + {G}", {"g": 3}, {"g": 1}))
    by_name = _one(df, ps.rms_contrast(f, {"site": "west"}, {"site": "north"}))
    _close([by_name["estimate"]], [by_code["estimate"]], 1e-12)
    p = _one(df, ps.rms_predict(f, "site"))
    assert p["level"] == ["north", "east", "west"]
    with pytest.raises(ValueError, match="not a level"):
        ps.rms_contrast(f"yc ~ x1 + {G}", {"g": "x"}, {"g": 1})
    t = ps.terms("yc ~ bs(x1, 5) + x2").with_knots(data)
    assert len(t["x1"].options["knots"]) == 5
    bare = ps.Terms(None, list(t.terms), t.exprs)
    with pytest.raises(ValueError, match="from a formula"):
        bare.with_knots(data)


def test_effects_per_group(data):
    df = pl.concat([data.with_columns(s=pl.lit("a")), data.with_columns(s=pl.lit("b"))])
    out = df.group_by("s").agg(ps.rms_summary(FORMULAS["OLS"]).alias("r")).sort("s")
    eff = out["r"].struct.field("effect").to_list()
    _close(eff[0], eff[1], 1e-12)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ps.rms_summary("~ x1"),
        lambda: ps.rms_summary("yc ~ poly(x1, 2)"),
        lambda: ps.rms_summary("yc ~ x1", model="poisson"),  # type: ignore[arg-type]
        lambda: ps.rms_summary("yc ~ x1", level=1.5),
        lambda: ps.rms_contrast("yc ~ x1", {"x9": 1}, {"x1": 2}),
        lambda: ps.rms_contrast("yc ~ x1", {"x1": 1}, {"x1": 2}, a2={"x1": 1}),
        lambda: ps.rms_contrast(f"yc ~ x1 + {G}", {"g": 7}, {"g": 1}),
        lambda: ps.rms_contrast("yc ~ x1", {"x1": float("nan")}, {"x1": 2}),
        lambda: ps.rms_predict("yc ~ x1", "x2"),
        lambda: ps.rms_predict("yc ~ x1", "x1", values=[]),
    ],
)
def test_effects_argument_errors(build):
    with pytest.raises(ValueError):
        build()


def test_effects_type_errors(data):
    with pytest.raises(TypeError):
        ps.rms_summary(3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ps.rms_contrast("yc ~ x1", [("x1", 1)], {"x1": 2})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# nomogram
# ---------------------------------------------------------------------------

NOM = rs.load("nomogram_validation.rs")
NOM_FORMULA = "y ~ rcs(age, 4) + cat(sex, c(0, 1)) + chol + grade"


@pytest.fixture(scope="module")
def nom_data():
    return pl.DataFrame(
        {"age": NOM["AGE"], "sex": NOM["SEX"], "chol": NOM["CHOL"], "grade": NOM["GRADE"]}
    )


def test_nomogram_fixture_is_pinned():
    for name in [
        "tests/fixtures/nomogram_validation.rs",
        "tests/r_scripts/generate_nomogram_validation.R",
    ]:
        assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name]


def test_rms_nomogram_from_fit_matches_rms(nom_data):
    out = ps.rms_nomogram_from_fit(
        NOM["BETA"], NOM_FORMULA, nom_data, linear_predictors=NOM["LP"], fun="plogis"
    )
    axes = out["axes"]
    for name in ["age", "sex", "chol", "grade"]:
        a = axes.filter(pl.col("axis") == name)
        key = name.upper()
        _close(a["value"], NOM[f"{key}_VALUES"], 1e-12, f"{name} values")
        _close(a["xbeta"], NOM[f"{key}_XBETA"], 1e-10, f"{name} xbeta")
        _close(a["points"], NOM[f"{key}_POINTS"], 1e-10, f"{name} points")
    assert axes.filter(pl.col("axis") == "sex")["level"].to_list() == ["0", "1"]
    assert axes.filter(pl.col("axis") == "age")["level"].null_count() == 13
    _close([out["scale"], out["intercept"]], NOM["SCALE_INTERCEPT"], 1e-10)
    _close(out["total_points"], NOM["TOTAL_POINTS"], 1e-12)
    _close(out["lp_at"], NOM["LP_AT"], 1e-12)
    _close(out["lp_points"], NOM["LP_POINTS"], 1e-10)
    _close(out["fun_at"], NOM["RISK_AT"], 1e-12)
    _close(out["fun_points"], NOM["RISK_POINTS"], 1e-10)


def test_rms_nomogram_from_fit_computes_linear_predictors(nom_data):
    with_lp = ps.rms_nomogram_from_fit(
        NOM["BETA"], NOM_FORMULA, nom_data, linear_predictors=NOM["LP"]
    )
    computed = ps.rms_nomogram_from_fit(NOM["BETA"], NOM_FORMULA, nom_data)
    _close(computed["lp_points"], with_lp["lp_points"], 1e-9)
    assert computed["fun_at"] == []
    ticks = ps.rms_nomogram_from_fit(
        NOM["BETA"], NOM_FORMULA, nom_data, values={"age": [30, 60], "sex": [1]}, fun="exp"
    )
    assert ticks["axes"].filter(pl.col("axis") == "age")["value"].to_list() == [30.0, 60.0]
    assert ticks["axes"].filter(pl.col("axis") == "sex")["level"].to_list() == ["1"]
    assert len(ticks["fun_at"]) > 0
    with pytest.raises(ValueError, match="beta has"):
        ps.rms_nomogram_from_fit(NOM["BETA"][:-1], NOM_FORMULA, nom_data)


def test_rms_nomogram_expression_matches_from_fit():
    rng = np.random.default_rng(11)
    n = 400
    df = pl.DataFrame(
        {
            "age": rng.normal(50, 10, n),
            "sex": rng.integers(0, 2, n).astype(float),
            "chol": rng.normal(200, 30, n),
        }
    )
    lin = (
        -6 + 0.08 * df["age"].to_numpy() + 0.6 * df["sex"].to_numpy() + 0.01 * df["chol"].to_numpy()
    )
    df = df.with_columns(y=pl.Series((rng.random(n) < 1 / (1 + np.exp(-lin))).astype(float)))
    f = "y ~ rcs(age, 4) + cat(sex, c(0, 1)) + chol"
    nom = df.select(ps.rms_nomogram(f, fun="plogis").alias("n"))["n"][0]
    t = ps.terms(f)
    m = ps.Logistic().fit(t.design(df).to_numpy(), df["y"].to_numpy())
    ref = ps.rms_nomogram_from_fit([m.intercept, *m.coefficients], f, df, fun="plogis")
    _close(nom["points"], ref["axes"]["points"], 1e-5)
    _close(nom["lp_points"], ref["lp_points"], 1e-5)
    assert nom["axis"] == ref["axes"]["axis"].to_list()
    assert nom["n_observations"] == n


@pytest.mark.parametrize(
    "build",
    [
        lambda: ps.rms_nomogram("y ~ rcs(x1, 4) * x2"),
        lambda: ps.rms_nomogram("y ~ x1", fun="probit"),  # type: ignore[arg-type]
        lambda: ps.rms_nomogram("y ~ x1", maxscale=0),
        lambda: ps.rms_nomogram("y ~ x1", nint=0),
        lambda: ps.rms_nomogram("y ~ x1", values={"x1": []}),
    ],
)
def test_rms_nomogram_errors(build):
    with pytest.raises(ValueError):
        build()


def test_rms_nomogram_type_errors(nom_data):
    with pytest.raises(TypeError):
        ps.rms_nomogram("y ~ x1", values=[1, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ps.rms_nomogram_from_fit(NOM["BETA"], NOM_FORMULA, nom_data.to_dict())  # type: ignore[arg-type]
