"""REG-02: diagnostics surface of anofox-regression 0.12 (phase 22).

* ``ps.breusch_pagan`` / ``ps.white_test`` vs ``lmtest::bptest``;
* ``OLS/WLS.partial_residuals`` / ``added_variable`` vs R
  ``residuals(type = "partial")`` and ``car::avPlot``'s ``lsfit`` formula;
* ``ps.detect_separation`` vs ``detectseparation::detect_separation``;
* leave-one-out / PRESS fields of ``augment`` (expression and PyModels),
  ``press()`` and ``Ridge.loo()``.

References: byte-identical copies of anofox-regression v0.12.2
``tests/fixtures/{predict_se,loo_press,approx_loo_glm}_validation.rs``
(sha256-pinned in ``tests/fixtures/rs_fixture.py``) and
``tests/fixtures/regression_surface_reference.csv`` (generator
``tests/fixtures/regression_surface_reference.R``).
"""

from __future__ import annotations

import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

FIX = Path(__file__).parent / "fixtures"
_spec = importlib.util.spec_from_file_location("rs_fixture", FIX / "rs_fixture.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

PSE = rs.load("predict_se_validation.rs")
LOO = rs.load("loo_press_validation.rs")
ALOO = rs.load("approx_loo_glm_validation.rs")


def _load_csv(path: Path) -> dict[str, np.ndarray]:
    vals: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with path.open() as fh:
        for row in csv.DictReader(fh):
            vals[row["name"]].append((int(row["index"]), float(row["value"])))
    return {k: np.array([v for _, v in sorted(rows)]) for k, rows in vals.items()}


REF = _load_csv(FIX / "regression_surface_reference.csv")


def close(got, want, rtol, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    err = np.abs(got - want) / np.maximum(np.abs(want), 1.0)
    assert np.all(err <= rtol), f"{what}: max rel err {err.max():.3e}"


X = np.c_[PSE["X1"], PSE["X2"]]
Y = np.array(PSE["Y_LIN"])
W = np.array(PSE["W"])
DF = pl.DataFrame({"y": Y, "x1": PSE["X1"], "x2": PSE["X2"]})


# ============================================================================
# Breusch-Pagan / White
# ============================================================================


@pytest.mark.parametrize("studentize,tag", [(True, "BP_KOENKER"), (False, "BP_CLASSIC")])
def test_breusch_pagan_matches_bptest(studentize, tag):
    r = DF.select(ps.breusch_pagan("y", "x1", "x2", studentize=studentize).alias("t"))["t"][0]
    close([r["statistic"], r["df"], r["p_value"]], PSE[tag], 1e-9, tag)


def test_white_test_matches_bptest_with_squares_and_cross_products():
    r = DF.select(ps.white_test("y", "x1", "x2").alias("t"))["t"][0]
    close([r["statistic"], r["df"], r["p_value"]], PSE["WHITE"], 1e-9, "white")


def test_heteroskedasticity_tests_drop_incomplete_rows_and_group_by():
    df = DF.with_columns(g=pl.lit(1))
    bad = pl.DataFrame({"y": [None, 3.0], "x1": [1.0, float("nan")], "x2": [0.0, 1.0], "g": 1})
    both = pl.concat([df, bad.cast(df.schema)])
    out = both.group_by("g").agg(ps.breusch_pagan("y", "x1", "x2").alias("t"))["t"][0]
    close([out["statistic"], out["df"], out["p_value"]], PSE["BP_KOENKER"], 1e-9, "drop")
    # Degenerate input: NaN fields, no exception.
    tiny = pl.DataFrame({"y": [1.0], "x1": [2.0]})
    r = tiny.select(ps.white_test("y", "x1").alias("t"))["t"][0]
    assert np.isnan(r["statistic"]) and np.isnan(r["p_value"])


# ============================================================================
# Partial residuals / added variable
# ============================================================================


@pytest.mark.parametrize("kind", ["OLS", "WLS"])
def test_partial_residuals_match_r(kind):
    m = ps.OLS().fit(X, Y) if kind == "OLS" else ps.WLS().fit(X, Y, W)
    pr = m.partial_residuals(X, Y)
    assert list(pr["terms"]) == [0, 1]
    close(pr["partial_residual"][:, 0], PSE[f"PARTIAL_{kind}_X1"], 1e-9, "x1")
    close(pr["partial_residual"][:, 1], PSE[f"PARTIAL_{kind}_X2"], 1e-9, "x2")
    resid = Y - m.predict(X)
    close(pr["partial_residual"] - pr["component"], np.c_[resid, resid], 1e-10, "resid")


def test_added_variable_matches_lsfit():
    av = ps.OLS().fit(X, Y).added_variable(X, Y)
    close(av["x_residual"][:, 0], PSE["AV_OLS_X1_X"], 1e-9, "x1 x")
    close(av["y_residual"][:, 0], PSE["AV_OLS_X1_Y"], 1e-9, "x1 y")
    close(av["x_residual"][:, 1], PSE["AV_OLS_X2_X"], 1e-9, "x2 x")
    close(av["y_residual"][:, 1], PSE["AV_OLS_X2_Y"], 1e-9, "x2 y")
    close(av["slope"], PSE["OLS_COEF"][1:], 1e-9, "slope = coef")
    avw = ps.WLS().fit(X, Y, W).added_variable(X, Y)
    close(avw["x_residual"][:, 0], PSE["AV_WLS_X1_X"], 1e-9, "wls x")
    close(avw["y_residual"][:, 0], PSE["AV_WLS_X1_Y"], 1e-9, "wls y")
    close(avw["slope"], PSE["WLS_COEF"][1:], 1e-9, "wls slope")


def test_added_variable_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="rows"):
        ps.OLS().fit(X, Y).added_variable(X, Y[:-1])


# ============================================================================
# detect_separation
# ============================================================================


def test_detect_separation_matches_detectseparation():
    df = pl.DataFrame(
        {"y": REF["SEP_Y"], "ny": REF["NOSEP_Y"], "x1": REF["SEP_X1"], "x2": REF["SEP_X2"]}
    )
    out = df.select(
        ps.detect_separation("y", "x1", "x2").alias("s"),
        ps.detect_separation("ny", "x1", "x2").alias("n"),
        ps.check_binary_separation("y", "x1", "x2").alias("c"),
    )
    s, n, c = out["s"][0], out["n"][0], out["c"][0]
    assert s["separated"] is bool(REF["SEP_OUTCOME"][0])
    # The slopes diverge exactly as in R. The intercept also diverges in both,
    # but its sign is not identified here (the classes are balanced, so the
    # intercept does not enter the LP objective): any optimal vertex is valid.
    assert s["infinite"][1:] == list(REF["SEP_COEF"][1:])
    assert np.isinf(s["infinite"][0]) and np.isinf(REF["SEP_COEF"][0])
    assert len(s["direction"]) == 3 and any(abs(v) > 0 for v in s["direction"])
    assert n["separated"] is bool(REF["NOSEP_OUTCOME"][0])
    assert n["infinite"] == list(REF["NOSEP_COEF"])
    assert all(v == 0 for v in n["direction"])
    # Separation by a combination of predictors: the per-predictor check
    # misses it.
    assert c["has_separation"] is False


def test_detect_separation_without_intercept_and_empty():
    df = pl.DataFrame({"y": [0.0, 0.0, 1.0, 1.0], "x": [-2.0, -1.0, 1.0, 2.0]})
    r = df.select(ps.detect_separation("y", "x", add_intercept=False).alias("s"))["s"][0]
    assert r["separated"] is True and r["infinite"] == [np.inf]
    empty = pl.DataFrame({"y": [None], "x": [1.0]}, schema={"y": pl.Float64, "x": pl.Float64})
    r = empty.select(ps.detect_separation("y", "x").alias("s"))["s"][0]
    assert r["separated"] is None and r["infinite"] == []


# ============================================================================
# augment LOO / PRESS
# ============================================================================

MT = pl.DataFrame({"mpg": LOO["MT_MPG"], "wt": LOO["MT_WT"], "hp": LOO["MT_HP"], "w": LOO["MT_W"]})
XMT = np.c_[LOO["MT_WT"], LOO["MT_HP"]]
YMT = np.array(LOO["MT_MPG"])


def test_augment_expression_appends_loo_fields_in_order():
    a = MT.select(ps.augment("mpg", "wt", "hp").alias("a"))["a"].struct.unnest()
    assert a.columns == [
        "fitted",
        "residual",
        "std_residual",
        "stud_residual",
        "leverage",
        "cooks_d",
        "dffits",
        "loo_residual",
        "loo_fitted",
        "approx_loo_fitted",
        "approx_loo_residual",
    ]
    close(a["loo_residual"].to_numpy(), LOO["OLS_LOO_RESID"], 1e-9, "loo resid")
    close(a["loo_fitted"].to_numpy(), LOO["OLS_LOO_FITTED"], 1e-9, "loo fitted")
    assert a["approx_loo_fitted"].is_nan().all()


def test_augment_expression_loo_no_intercept_and_wls():
    a = MT.select(ps.augment("mpg", "wt", "hp", add_intercept=False).alias("a"))[
        "a"
    ].struct.unnest()
    close(a["loo_residual"].to_numpy(), LOO["OLS0_LOO_RESID"], 1e-9, "ols0")
    close(a["loo_fitted"].to_numpy(), LOO["OLS0_LOO_FITTED"], 1e-9, "ols0 fitted")
    a = MT.select(ps.augment("mpg", "wt", "hp", model="wls", weights="w").alias("a"))[
        "a"
    ].struct.unnest()
    close(a["loo_residual"].to_numpy(), LOO["WLS_LOO_RESID"], 1e-9, "wls")
    close(a["loo_fitted"].to_numpy(), LOO["WLS_LOO_FITTED"], 1e-9, "wls fitted")


def test_pymodel_augment_and_press_match_r():
    ols = ps.OLS().fit(XMT, YMT)
    a = ols.augment(XMT, YMT)
    close(a["loo_residual"], LOO["OLS_LOO_RESID"], 1e-9, "resid")
    close(a["loo_fitted"], LOO["OLS_LOO_FITTED"], 1e-9, "fitted")
    p = ols.press(XMT, YMT)
    close(
        [p["press"], p["press_rmse"], p["loo_r_squared"]],
        [LOO["OLS_PRESS"], LOO["OLS_PRESS_RMSE"], LOO["OLS_LOO_R2"]],
        1e-9,
        "ols press",
    )
    assert p["n"] == 32
    p0 = ps.OLS(add_intercept=False).fit(XMT, YMT).press(XMT, YMT)
    close(
        [p0["press"], p0["press_rmse"], p0["loo_r_squared"]],
        [LOO["OLS0_PRESS"], LOO["OLS0_PRESS_RMSE"], LOO["OLS0_LOO_R2"]],
        1e-9,
        "ols0 press",
    )
    wls = ps.WLS().fit(XMT, YMT, np.array(LOO["MT_W"]))
    pw = wls.press(XMT, YMT)
    close(
        [pw["press"], pw["press_rmse"], pw["loo_r_squared"]],
        [LOO["WLS_PRESS"], LOO["WLS_PRESS_RMSE"], LOO["WLS_LOO_R2"]],
        1e-9,
        "wls press",
    )
    close(wls.augment(XMT, YMT)["loo_residual"], LOO["WLS_LOO_RESID"], 1e-9, "wls resid")


def test_loo_is_nan_at_leverage_one():
    x = np.c_[LOO["H1_X"], LOO["H1_D"]]
    y = np.array(LOO["H1_Y"])
    a = ps.OLS().fit(x, y).augment(x, y)
    ref = np.array(LOO["H1_LOO_RESID"])
    assert np.array_equal(np.isnan(a["loo_residual"]), np.isnan(ref))
    close(a["loo_residual"][~np.isnan(ref)], ref[~np.isnan(ref)], 1e-9, "h1")


@pytest.mark.parametrize(
    "cls,y,cols,tag",
    [
        (ps.Poisson, "MT_CARB", ("MT_WT", "MT_HP"), "POIS"),
        (ps.Logistic, "MT_VS", ("MT_MPG", "MT_WT"), "LOGIT"),
        (ps.Gamma, "MT_MPG", ("MT_WT", "MT_HP"), "GAMMA"),
    ],
)
def test_glm_augment_approx_loo_matches_r(cls, y, cols, tag):
    x = np.c_[ALOO[cols[0]], ALOO[cols[1]]]
    yv = np.array(ALOO[y])
    m = cls(tol=1e-12, max_iter=200).fit(x, yv)
    a = m.augment(x, yv)
    close(a["fitted"], ALOO[f"{tag}_FITTED"], 1e-7, "fitted")
    close(a["approx_loo_fitted"], ALOO[f"{tag}_APPROX_LOO_FITTED"], 1e-7, "approx fitted")
    close(a["approx_loo_residual"], ALOO[f"{tag}_APPROX_LOO_RESID"], 1e-7, "approx resid")
    assert np.isnan(a["loo_residual"]).all()


def test_glm_augment_expression_approx_loo():
    df = pl.DataFrame({"carb": ALOO["MT_CARB"], "wt": ALOO["MT_WT"], "hp": ALOO["MT_HP"]})
    a = df.select(ps.augment("carb", "wt", "hp", model="poisson", tol=1e-12).alias("a"))[
        "a"
    ].struct.unnest()
    close(a["approx_loo_fitted"].to_numpy(), ALOO["POIS_APPROX_LOO_FITTED"], 1e-7, "pois")


# ============================================================================
# Ridge LOO
# ============================================================================


def test_ridge_loo_matches_brute_force_refits():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(25, 3))
    y = x @ [1.0, -0.5, 0.25] + rng.normal(scale=0.3, size=25)
    m = ps.Ridge(lambda_=0.7).fit(x, y)
    loo = m.loo(x, y)
    brute = np.empty(25)
    for i in range(25):
        keep = np.arange(25) != i
        brute[i] = ps.Ridge(lambda_=0.7).fit(x[keep], y[keep]).predict(x[i : i + 1])[0]
    close(loo["loo_fitted"], brute, 1e-9, "loo fitted")
    close(loo["loo_residual"], y - brute, 1e-9, "loo resid")
    assert loo["press"] == pytest.approx(np.sum((y - brute) ** 2), rel=1e-9)
    assert np.all((loo["leverage"] > 0) & (loo["leverage"] < 1))
    # lambda = 0 reduces to the OLS PRESS.
    p0 = ps.Ridge(lambda_=0.0).fit(XMT, YMT).loo(XMT, YMT)
    assert p0["press"] == pytest.approx(LOO["OLS_PRESS"], rel=1e-8)
