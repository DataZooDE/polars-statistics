"""v0.11.0 Phase 27 slice C: quantile inference (audit F2) and ``na_action`` (audit F17).

* ``Quantile.inference`` / ``predict_interval`` / ``process`` /
  ``hall_sheather_bandwidth`` and the ``ps.quantile_summary(se=)``,
  ``ps.quantile_predict(interval="confidence")`` and ``ps.quantile_process``
  expressions against ``quantreg::summary.rq(se = "iid" | "nid")``,
  ``predict.rq(interval = "confidence")`` and ``rq(tau = 1:9/10)``; the
  ``(x, y)`` bootstrap is seeded (same seed, same SEs) and checked loosely
  against R's ``R = 4000`` bootstrap SE (different RNG).
* ``na_action`` on OLS, WLS, Ridge, ElasticNet and the classic GLMs:
  ``"exclude"`` pads residuals / fitted values with NaN as R ``na.exclude``
  (``lm`` / ``glm(poisson)``), ``"omit"`` (default) fits the complete cases,
  ``"fail"`` raises.

References: byte-identical copies of anofox-regression v0.12.2
``tests/fixtures/quantile_inference_validation.rs``
(``tests/r_scripts/generate_quantile_inference_validation.R``, quantreg 6.1),
``tests/r_validation_quantile_predict_interval.rs``
(``generate_quantile_predict_interval_validation.R``),
``tests/issue205_na_exclude.rs`` and
``tests/r_scripts/generate_na_exclude_validation.R``; the ``omit`` / ``fail``
checks follow ``tests/issue176_na_action.rs``. Pinned in
``tests/fixtures/rs_fixture.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest
from scipy import stats

FIX = Path(__file__).parent / "fixtures"
_spec = importlib.util.spec_from_file_location("rs_fixture", FIX / "rs_fixture.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

QI = rs.load("quantile_inference_validation.rs")
QP = rs.load("r_validation_quantile_predict_interval.rs")
NA = rs.load("issue205_na_exclude.rs")

XQ = np.column_stack([QI["X1"], QI["X2"]])
YQ = np.asarray(QI["Y"])
XP = np.column_stack([QP["X1"], QP["X2"]])
YP = np.asarray(QP["Y"])
NEW = np.column_stack([QP["NEW_X1"], QP["NEW_X2"]])


def test_vendored_fixtures_are_pinned():
    for name in (
        "tests/fixtures/quantile_inference_validation.rs",
        "tests/r_validation_quantile_predict_interval.rs",
        "tests/issue205_na_exclude.rs",
        "tests/r_scripts/generate_na_exclude_validation.R",
    ):
        assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name], name


# ============================================================================
# Quantile inference (summary.rq)
# ============================================================================


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("se", ["iid", "nid"])
def test_inference_matches_summary_rq(k, se):
    tau = QI["TAUS"][k - 1]
    pre = f"T{k}_{se.upper()}"
    m = ps.Quantile(tau=tau).fit(XQ, YQ)
    inf = m.inference(XQ, YQ, se=se, level=0.95)
    np.testing.assert_allclose(inf["estimate"], QI[pre + "_COEF"], atol=1e-8)
    np.testing.assert_allclose(inf["std_error"], QI[pre + "_SE"], atol=1e-8)
    np.testing.assert_allclose(inf["statistic"], QI[pre + "_T"], atol=1e-6)
    np.testing.assert_allclose(inf["p_value"], QI[pre + "_P"], atol=1e-8)
    q = stats.t.ppf(0.975, len(YQ) - 3)
    coef, sev = np.asarray(QI[pre + "_COEF"]), np.asarray(QI[pre + "_SE"])
    np.testing.assert_allclose(inf["conf_low"], coef - q * sev, atol=1e-8)
    np.testing.assert_allclose(inf["conf_high"], coef + q * sev, atol=1e-8)
    assert inf["df_residual"] == len(YQ) - 3
    assert inf["covariance"].shape == (3, 3)
    assert inf["se"] == se and inf["tau"] == tau
    assert np.isfinite(inf["bandwidth"])
    assert np.isfinite(inf["sparsity"]) == (se == "iid")


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("se", ["iid", "nid"])
def test_quantile_summary_expression_se_matches_summary_rq(k, se):
    tau = QI["TAUS"][k - 1]
    pre = f"T{k}_{se.upper()}"
    df = pl.DataFrame({"y": YQ, "x1": XQ[:, 0], "x2": XQ[:, 1]})
    out = df.select(ps.quantile_summary("y", "x1", "x2", tau=tau, se=se).alias("s"))
    rows = out.explode("s").unnest("s")
    assert rows["term"].to_list() == ["intercept", "x1", "x2"]
    np.testing.assert_allclose(rows["estimate"], QI[pre + "_COEF"], atol=1e-8)
    np.testing.assert_allclose(rows["std_error"], QI[pre + "_SE"], atol=1e-8)
    np.testing.assert_allclose(rows["statistic"], QI[pre + "_T"], atol=1e-6)
    np.testing.assert_allclose(rows["p_value"], QI[pre + "_P"], atol=1e-8)


def test_quantile_summary_default_keeps_nan_inference():
    df = pl.DataFrame({"y": YQ, "x1": XQ[:, 0], "x2": XQ[:, 1]})
    rows = df.select(ps.quantile_summary("y", "x1", "x2").alias("s")).explode("s").unnest("s")
    assert rows.columns == ["term", "estimate", "std_error", "statistic", "p_value"]
    assert rows["std_error"].is_nan().all()
    assert rows["p_value"].is_nan().all()
    np.testing.assert_allclose(rows["estimate"], QI["T2_IID_COEF"], atol=1e-8)


def test_bootstrap_is_seeded_and_close_to_r():
    m = ps.Quantile(tau=0.5).fit(XQ, YQ)
    a = m.inference(XQ, YQ, se="boot", n_boot=400, seed=7)
    b = m.inference(XQ, YQ, se="boot", n_boot=400, seed=7)
    np.testing.assert_array_equal(a["std_error"], b["std_error"])
    assert a["n_boot"] == 400
    # Different RNG than R: R = 4000 bootstrap SE within 20 %.
    rel = np.abs(a["std_error"] / np.asarray(QI["BOOT_MEDIAN_SE"]) - 1.0)
    assert np.all(rel < 0.2), rel
    c = m.inference(XQ, YQ, se="boot", n_boot=400, seed=8)
    assert not np.array_equal(a["std_error"], c["std_error"])
    df = pl.DataFrame({"y": YQ, "x1": XQ[:, 0], "x2": XQ[:, 1]})
    rows = (
        df.select(ps.quantile_summary("y", "x1", "x2", se="boot", n_boot=400, seed=7).alias("s"))
        .explode("s")
        .unnest("s")
    )
    np.testing.assert_allclose(rows["std_error"], a["std_error"], rtol=1e-12)


def test_inference_rejects_weighted_and_penalized_fits():
    w = np.ones(len(YQ))
    with pytest.raises(ValueError):
        ps.Quantile().fit(XQ, YQ, w).inference(XQ, YQ)
    with pytest.raises(ValueError):
        ps.Quantile(alpha=0.1).fit(XQ, YQ).inference(XQ, YQ)
    with pytest.raises(ValueError, match="se"):
        ps.Quantile().fit(XQ, YQ).inference(XQ, YQ, se="rank")
    df = pl.DataFrame({"y": YQ, "x1": XQ[:, 0], "x2": XQ[:, 1]})
    with pytest.raises(Exception, match="alpha"):
        df.select(ps.quantile_summary("y", "x1", "x2", alpha=0.1, se="nid"))


def test_hall_sheather_bandwidth_matches_quantreg():
    # quantreg::bandwidth.rq(0.5, 100) = 0.2093160469 (Hall-Sheather)
    assert ps.Quantile.hall_sheather_bandwidth(0.5, 100) == pytest.approx(0.2093160469, abs=1e-9)
    inf = ps.Quantile(tau=0.25).fit(XQ, YQ).inference(XQ, YQ, se="iid")
    assert inf["bandwidth"] == pytest.approx(ps.Quantile.hall_sheather_bandwidth(0.25, len(YQ)))
    with pytest.raises(ValueError):
        ps.Quantile.hall_sheather_bandwidth(1.0, 10)


# ============================================================================
# Quantile process (rq(tau = 1:9/10))
# ============================================================================


def test_process_matches_rq_taus():
    taus = QI["PROCESS_TAUS"]
    want = np.asarray(QI["PROCESS_COEF"]).reshape(len(taus), 3)  # column-major 3 x 9
    out = ps.Quantile().process(XQ, YQ, taus, se="nid", level=0.9)
    np.testing.assert_allclose(out["taus"], taus)
    np.testing.assert_allclose(out["estimate"], want, atol=1e-8)
    assert np.all(np.isfinite(out["std_error"])) and np.all(out["std_error"] > 0)
    no_se = ps.Quantile().process(XQ, YQ, [0.5])
    assert np.isnan(no_se["std_error"]).all()
    np.testing.assert_allclose(no_se["estimate"][0], want[4], atol=1e-8)


def test_process_expression_matches_rq_taus():
    taus = QI["PROCESS_TAUS"]
    want = np.asarray(QI["PROCESS_COEF"]).reshape(len(taus), 3)
    df = pl.DataFrame({"y": YQ, "x1": XQ[:, 0], "x2": XQ[:, 1]})
    rows = (
        df.select(ps.quantile_process("y", "x1", "x2", taus=taus, se="nid").alias("p"))
        .explode("p")
        .unnest("p")
    )
    assert rows.columns == [
        "tau",
        "term",
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]
    assert rows.height == 27
    np.testing.assert_allclose(rows["estimate"].to_numpy().reshape(9, 3), want, atol=1e-8)
    # the tau = 0.5 rows agree with summary.rq(se = "nid")
    sel = rows.filter(pl.col("tau") == 0.5)
    np.testing.assert_allclose(sel["std_error"], QI["T2_NID_SE"], atol=1e-8)
    grouped = (
        pl.concat([df.with_columns(g=pl.lit(0)), df.with_columns(g=pl.lit(1))])
        .group_by("g")
        .agg(ps.quantile_process("y", "x1", "x2", taus=[0.5]).alias("p"))
    )
    assert grouped["p"].list.len().to_list() == [3, 3]


# ============================================================================
# Quantile prediction intervals (predict.rq)
# ============================================================================

CASES = [
    (0.5, "iid", 0.95, "IID_TAU50_L95"),
    (0.5, "iid", 0.8, "IID_TAU50_L80"),
    (0.25, "iid", 0.95, "IID_TAU25_L95"),
    (0.25, "iid", 0.8, "IID_TAU25_L80"),
    (0.5, "nid", 0.95, "NID_TAU50_L95"),
    (0.5, "nid", 0.8, "NID_TAU50_L80"),
    (0.25, "nid", 0.95, "NID_TAU25_L95"),
    (0.25, "nid", 0.8, "NID_TAU25_L80"),
]


def _check_interval(got_fit, got_lo, got_hi, want):
    w = np.asarray(want)
    for got, ref in ((got_fit, w[:3]), (got_lo, w[3:6]), (got_hi, w[6:])):
        np.testing.assert_allclose(got, ref, atol=1e-8 * (1 + np.abs(ref).max()))


@pytest.mark.parametrize(("tau", "se", "level", "key"), CASES)
def test_predict_interval_matches_predict_rq(tau, se, level, key):
    m = ps.Quantile(tau=tau).fit(XP, YP)
    m.inference(XP, YP, se=se)
    p = m.predict_interval(NEW, level=level)
    _check_interval(p["fit"], p["lower"], p["upper"], QP[key])
    q = stats.t.ppf(1 - (1 - level) / 2, len(YP) - 3)
    np.testing.assert_allclose(p["se"], (p["upper"] - p["fit"]) / q, rtol=1e-10)


def test_predict_interval_without_intercept_matches_predict_rq():
    m = ps.Quantile(tau=0.5, add_intercept=False).fit(XP, YP)
    m.inference(XP, YP, se="nid")
    p = m.predict_interval(NEW, level=0.9)
    _check_interval(p["fit"], p["lower"], p["upper"], QP["NID_NOINT_TAU50_L90"])


def test_predict_interval_needs_inference():
    m = ps.Quantile().fit(XP, YP)
    with pytest.raises(RuntimeError, match="inference"):
        m.predict_interval(NEW)
    m.inference(XP, YP)
    with pytest.raises(ValueError):
        m.predict_interval(NEW, level=1.0)
    m.fit(XP, YP)  # refitting drops the stored covariance
    with pytest.raises(RuntimeError):
        m.predict_interval(NEW)


@pytest.mark.parametrize(("tau", "se", "level", "key"), CASES)
def test_quantile_predict_expression_intervals_match_predict_rq(tau, se, level, key):
    # Training rows (y set) plus the 3 new rows (y null, kept for prediction).
    df = pl.DataFrame(
        {
            "y": [*YP.tolist(), None, None, None],
            "x1": [*XP[:, 0].tolist(), *NEW[:, 0].tolist()],
            "x2": [*XP[:, 1].tolist(), *NEW[:, 1].tolist()],
        }
    )
    out = df.select(
        ps.quantile_predict(
            "y",
            "x1",
            "x2",
            tau=tau,
            null_policy="drop_y_zero_x",
            interval="confidence",
            level=level,
            se=se,
        ).alias("p")
    ).unnest("p")
    tail = out.tail(3)
    _check_interval(
        tail["quantile_prediction"], tail["quantile_lower"], tail["quantile_upper"], QP[key]
    )


def test_quantile_predict_default_intervals_stay_nan():
    df = pl.DataFrame({"y": YP, "x1": XP[:, 0], "x2": XP[:, 1]})
    out = df.select(ps.quantile_predict("y", "x1", "x2").alias("p")).unnest("p")
    assert out["quantile_lower"].is_nan().all()
    with pytest.raises(Exception, match="confidence"):
        df.select(ps.quantile_predict("y", "x1", "x2", interval="prediction"))


# ============================================================================
# na_action (R na.action)
# ============================================================================

N = NA["N"]
XN = np.column_stack([NA["X1"], NA["X2"]])
YN = np.asarray(NA["Y"])
YC = np.asarray(NA["YC"])


def _same_nan(got, want, tol):
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], atol=tol)


def test_ols_exclude_pads_like_lm_na_exclude():
    m = ps.OLS(na_action="exclude").fit(XN, YN)
    assert m.na_action == "exclude"
    assert m.n_na_removed == 3
    assert m.n_observations == N - 3
    _same_nan(m.residuals, NA["OLS_RESID"], 1e-10)
    _same_nan(m.fitted_values, NA["OLS_FITTED"], 1e-10)


def test_poisson_exclude_pads_like_glm_na_exclude():
    m = ps.Poisson(na_action="exclude", tol=1e-12).fit(XN, YC)
    _same_nan(m.residuals, NA["POIS_RESID"], 1e-8)
    _same_nan(m.fitted_values, NA["POIS_FITTED"], 1e-8)
    for name in ("deviance_residuals", "pearson_residuals", "working_residuals"):
        r = getattr(m, name)
        assert r.shape == (N,)
        assert np.array_equal(np.isnan(r), np.isnan(np.asarray(NA["POIS_RESID"])))


def test_default_and_omit_keep_complete_case_lengths():
    for kw in ({}, {"na_action": "omit"}):
        m = ps.OLS(**kw).fit(XN, YN)
        assert m.na_action == "omit"
        assert m.n_na_removed == 3
        assert len(m.residuals) == N - 3
        ok = ~np.isnan(np.asarray(NA["OLS_RESID"]))
        np.testing.assert_allclose(m.residuals, np.asarray(NA["OLS_RESID"])[ok], atol=1e-10)
    p = ps.Poisson(tol=1e-12).fit(XN, YC)
    assert len(p.deviance_residuals) == N - 3


def _shift(y):
    return np.where(np.isnan(y), np.nan, np.abs(y) + 1.0)


GLM_CASES = [
    (ps.Ridge, {"lambda_": 0.5}, "y"),
    (ps.ElasticNet, {"lambda_": 0.1}, "y"),
    (ps.Logistic, {"lambda_": 1.0}, "bin"),  # separated data: ridge-stabilized
    (ps.Probit, {"lambda_": 1.0}, "bin"),  # separated data: ridge-stabilized
    (ps.Cloglog, {"lambda_": 1.0}, "bin"),  # separated data: ridge-stabilized
    (ps.Poisson, {}, "count"),
    (ps.NegativeBinomial, {}, "count"),
    (ps.Gamma, {}, "pos"),
    (ps.Tweedie, {"var_power": 1.5}, "pos"),
]


def _target(kind):
    if kind == "y":
        return YN
    if kind == "bin":
        return np.where(np.isnan(YN), np.nan, (YN > 2.5).astype(float))
    if kind == "count":
        return YC
    return _shift(YN)


@pytest.mark.parametrize(("cls", "kw", "kind"), GLM_CASES)
def test_omit_and_exclude_equal_complete_case_fit(cls, kw, kind):
    y = _target(kind)
    keep = ~(np.isnan(XN).any(axis=1) | np.isnan(y))
    base = cls(**kw).fit(XN[keep], y[keep])
    for action in (None, "omit", "exclude"):
        m = cls(**kw, na_action=action).fit(XN, y)
        np.testing.assert_allclose(m.coefficients, base.coefficients, rtol=1e-10, atol=1e-12)
        assert m.n_na_removed == 3
        resid = m.residuals
        if action == "exclude":
            assert resid.shape == (N,)
            assert np.array_equal(np.isnan(resid), ~keep)
            np.testing.assert_allclose(resid[keep], base.residuals, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(m.fitted_values[keep], base.fitted_values, rtol=1e-10)
        else:
            assert resid.shape == (keep.sum(),)


@pytest.mark.parametrize(
    "cls",
    [
        ps.OLS,
        ps.Ridge,
        ps.ElasticNet,
        ps.Logistic,
        ps.Probit,
        ps.Cloglog,
        ps.Poisson,
        ps.NegativeBinomial,
        ps.Gamma,
        ps.Tweedie,
    ],
)
def test_fail_raises_on_nan(cls):
    y = np.where(np.isnan(YN), np.nan, (YN > 2.5).astype(float) + 1.0)
    with pytest.raises(ValueError, match="NA"):
        cls(na_action="fail").fit(XN, y)


def test_wls_na_action_and_row_aligned_weights():
    w = np.ones(N)
    keep = ~(np.isnan(XN).any(axis=1) | np.isnan(YN))
    # weights are row-aligned: NaN rows cannot be dropped (upstream refuses)
    with pytest.raises(ValueError, match="weights"):
        ps.WLS(na_action="exclude").fit(XN, YN, w)
    with pytest.raises(ValueError, match="NA"):
        ps.WLS(na_action="fail").fit(XN, YN, w)
    m = ps.WLS(na_action="exclude").fit(XN[keep], YN[keep], w[keep])
    assert m.na_action == "exclude" and m.n_na_removed == 0


def test_glm_offset_with_nan_cannot_be_omitted():
    with pytest.raises(ValueError, match="offset"):
        ps.Poisson(na_action="omit").fit(XN, YC, offset=np.zeros(N))


def test_unknown_na_action_is_rejected():
    with pytest.raises(ValueError, match="na_action"):
        ps.OLS(na_action="drop")
