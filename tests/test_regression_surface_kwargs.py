"""REG-03: model kwargs and fields of anofox-regression 0.12 (phase 22).

* Poisson / Gamma / Tweedie prior ``weights`` and Poisson
  ``estimate_dispersion`` vs R ``glm(weights = )`` / ``quasipoisson``;
* Quantile ``alpha`` (L1) vs scikit-learn ``QuantileRegressor``;
* Huber ``scale="joint"`` vs scikit-learn ``HuberRegressor``;
* Ridge ``conditioning_aware``;
* Theil–Sen confidence intervals vs ``trend::sens.slope`` / Kendall;
* GLMM Satterthwaite df, ``vcov``, random-effect SEs vs ``lmerTest`` / lme4;
* BayesianRidge / ARD ``credible_intervals`` / ``predict_std`` vs sklearn;
* PSpline ``lambda_`` vs ``mgcv`` ``sp``.

References: byte-identical copies of anofox-regression v0.12.2 fixtures
(sha256-pinned in ``tests/fixtures/rs_fixture.py``) and
``tests/fixtures/regression_surface_reference.csv``.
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
    assert np.all(err <= rtol), f"{what}: max rel err {err.max():.3e}\n{got}\n{want}"


# ============================================================================
# GLM prior weights / quasi-Poisson
# ============================================================================

GW = rs.load("glm_weights_validation.rs")
XW = np.c_[GW["X1"], GW["X2"]]
WW = np.array(GW["W"])


def _coef(m):
    return np.r_[m.intercept, m.coefficients]


def _se(m):
    return np.r_[m.intercept_std_error, m.std_errors]


@pytest.mark.parametrize(
    "tag,make,y",
    [
        ("POIS", lambda: ps.Poisson(tol=1e-12, max_iter=200), "Y_POIS"),
        ("QPOIS", lambda: ps.Poisson(tol=1e-12, max_iter=200, estimate_dispersion=True), "Y_POIS"),
        ("GAMMA", lambda: ps.Gamma(tol=1e-12, max_iter=200), "Y_GAMMA"),
        (
            "TW",
            lambda: ps.Tweedie(var_power=1.5, link_power=0.0, tol=1e-12, max_iter=200),
            "Y_TW",
        ),
    ],
)
def test_glm_prior_weights_match_r(tag, make, y):
    m = make().fit(XW, np.array(GW[y]), weights=WW)
    close(_coef(m), GW[f"{tag}_COEF"], 1e-6, "coef")
    close(_se(m), GW[f"{tag}_SE"], 1e-6, "se")
    if tag in ("POIS", "QPOIS"):
        assert m.dispersion == pytest.approx(GW[f"{tag}_DISP"], rel=1e-7)


def test_glm_weights_none_equals_unit_weights_and_validation():
    y = np.array(GW["Y_POIS"])
    a = ps.Poisson().fit(XW, y)
    b = ps.Poisson().fit(XW, y, weights=np.ones(len(y)))
    close(_coef(a), _coef(b), 1e-12, "unit weights")
    with pytest.raises(ValueError, match="weights"):
        ps.Poisson().fit(XW, y, weights=np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        ps.Gamma().fit(XW, np.array(GW["Y_GAMMA"]), weights=-WW)


def test_poisson_dispersion_default_is_one():
    m = ps.Poisson().fit(XW, np.array(GW["Y_POIS"]))
    assert m.dispersion == 1.0


# ============================================================================
# Quantile alpha (L1)
# ============================================================================

QL = rs.load("quantile_l1_validation.rs")
XQ = np.array(QL["X"]).reshape(50, 4)
YQ = np.array(QL["Y"])
WQ = np.array(QL["W"])


@pytest.mark.parametrize("case", QL["CASES"], ids=lambda c: f"tau{c[0]}-a{c[1]}-i{c[2]}-w{c[3]}")
def test_quantile_l1_matches_sklearn(case):
    tau, alpha, intercept, weighted, coef, b0, _obj = case
    m = ps.Quantile(tau=tau, alpha=alpha, add_intercept=intercept).fit(
        XQ, YQ, weights=WQ if weighted else None
    )
    close(m.coefficients, coef, 1e-8, "coef")
    assert (m.intercept or 0.0) == pytest.approx(b0, abs=1e-8)
    for got, want in zip(m.coefficients, coef):
        if want == 0.0:
            assert got == 0.0
    assert m.alpha == alpha


def test_quantile_alpha_expression_matches_pymodel():
    tau, alpha, intercept, weighted, coef, b0, _obj = next(
        c for c in QL["CASES"] if c[1] == 0.05 and c[2] and not c[3]
    )
    df = pl.DataFrame({"y": YQ, **{f"x{j}": XQ[:, j] for j in range(4)}})
    r = df.select(
        ps.quantile("y", "x0", "x1", "x2", "x3", tau=tau, alpha=alpha).alias("q")
    )["q"][0]
    close(r["coefficients"], coef, 1e-8, "expr coef")
    assert r["intercept"] == pytest.approx(b0, abs=1e-8)
    with pytest.raises(ValueError, match="alpha"):
        ps.quantile("y", "x0", alpha=-1.0)
    with pytest.raises(ValueError, match="alpha"):
        ps.Quantile(alpha=-0.5)


# ============================================================================
# Huber joint scale
# ============================================================================

HJ = rs.load("huber_joint_validation.rs")


def _huber_data(which):
    if which == 0:
        return np.array(HJ["X_DIAB"]).reshape(120, 10), np.array(HJ["Y_DIAB"])
    return np.array(HJ["X_SYN"]).reshape(60, 2), np.array(HJ["Y_SYN"])


def _huber_objective(x, y, eps, alpha, coef, b0, s):
    r = y - b0 - x @ coef
    small = np.abs(r) <= eps * s
    loss = np.where(small, r * r / s, 2.0 * eps * np.abs(r) - eps * eps * s)
    return len(y) * s + alpha * np.sum(coef**2) + loss.sum()


@pytest.mark.parametrize(
    "case", HJ["CASES"], ids=lambda c: f"d{c[0]}-e{c[1]}-a{c[2]}-i{c[3]}"
)
def test_huber_joint_scale_matches_sklearn(case):
    which, eps, alpha, intercept, coef, b0, scale, n_out, obj = case
    x, y = _huber_data(which)
    m = ps.Huber(epsilon=eps, alpha=alpha, add_intercept=intercept, scale="joint", tol=1e-10)
    m.fit(x, y)
    got_b0 = m.intercept or 0.0
    ours = _huber_objective(x, y, eps, alpha, m.coefficients, got_b0, m.scale)
    assert ours <= obj * (1.0 + 1e-12)
    if which == 1:
        close(m.coefficients, coef, 5e-5, "coef")
        close([got_b0, m.scale], [b0, scale], 5e-5, "intercept / scale")
        assert m.n_outliers == n_out
    else:
        sd = y.std()
        assert np.all(np.abs((got_b0 + x @ m.coefficients) - (b0 + x @ np.array(coef))) < 5e-3 * sd)
        assert m.scale == pytest.approx(scale, rel=1e-3)


def test_huber_scale_default_is_mad_and_expression_option():
    x, y = _huber_data(1)
    mad = ps.Huber().fit(x, y)
    joint = ps.Huber(scale="joint").fit(x, y)
    assert mad.scale == ps.Huber(scale="mad").fit(x, y).scale
    assert abs(joint.scale - mad.scale) > 1e-3
    df = pl.DataFrame({"y": y, "a": x[:, 0], "b": x[:, 1]})
    r = df.select(ps.huber("y", "a", "b", scale="joint").alias("h"))["h"][0]
    close(r["coefficients"], joint.coefficients, 1e-10, "expr joint")
    r0 = df.select(ps.huber("y", "a", "b").alias("h"))["h"][0]
    close(r0["coefficients"], mad.coefficients, 1e-10, "expr mad")
    with pytest.raises(ValueError, match="scale"):
        ps.Huber(scale="bogus")
    with pytest.raises(ValueError, match="scale"):
        ps.huber("y", "a", scale="bogus")


# ============================================================================
# Ridge conditioning_aware
# ============================================================================


def test_ridge_conditioning_aware_picks_lambda_by_conditioning():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 3))
    y = x @ [1.0, 2.0, -1.0] + rng.normal(scale=0.1, size=40)
    well = ps.Ridge(lambda_=5.0, conditioning_aware=(1e-6, 1e6)).fit(x, y)
    assert well.effective_lambda == pytest.approx(1e-6)
    close(well.coefficients, ps.Ridge(lambda_=1e-6).fit(x, y).coefficients, 1e-12, "small")
    # Near-collinear design: condition number above the threshold keeps lambda_.
    xc = np.c_[x[:, 0], x[:, 0] + 1e-6 * x[:, 1], x[:, 2]]
    ill = ps.Ridge(lambda_=5.0, conditioning_aware=(1e-6, 1e6)).fit(xc, y)
    assert ill.effective_lambda == pytest.approx(5.0)
    close(ill.coefficients, ps.Ridge(lambda_=5.0).fit(xc, y).coefficients, 1e-12, "big")
    assert ps.Ridge(lambda_=2.0).fit(x, y).effective_lambda == 2.0
    with pytest.raises(ValueError):
        ps.Ridge(conditioning_aware=(-1.0, 10.0))


# ============================================================================
# Theil-Sen confidence intervals
# ============================================================================

TS = rs.load("theil_sen_ci_validation.rs")


@pytest.mark.parametrize("level,tag", [(0.95, "95"), (0.9, "90")])
def test_theil_sen_exact_interval_matches_sens_slope(level, tag):
    y = np.array(TS["Y_SENS"])
    t = np.arange(1, len(y) + 1, dtype=float)[:, None]
    m = ps.TheilSen(compute_inference=True, confidence_level=level).fit(t, y)
    assert m.ci_method == "exact"
    close(m.coefficients, [TS[f"SENS_SLOPE_{tag}"]], 1e-12, "slope")
    close(m.conf_interval_lower, [TS[f"SENS_LO_{tag}"]], 1e-12, "lower")
    close(m.conf_interval_upper, [TS[f"SENS_HI_{tag}"]], 1e-12, "upper")
    close(m.t_statistics, [TS[f"SENS_Z_{tag}"]], 1e-10, "z")
    close(m.p_values, [TS[f"SENS_P_{tag}"]], 1e-8, "p")
    assert m.std_errors is None and m.intercept_conf_interval is None


def test_theil_sen_exact_interval_with_ties():
    x = np.array(TS["X_TIES"])[:, None]
    y = np.array(TS["Y_TIES"])
    m = ps.TheilSen(compute_inference=True, ci_method="exact").fit(x, y)
    close(m.coefficients, [TS["TIES_SLOPE"]], 1e-12, "slope")
    close(m.conf_interval_lower, [TS["TIES_LO"]], 1e-12, "lo")
    close(m.conf_interval_upper, [TS["TIES_HI"]], 1e-12, "hi")
    close(m.t_statistics, [TS["TIES_Z"]], 1e-10, "z")
    close(m.p_values, [TS["TIES_P"]], 1e-8, "p")


def test_theil_sen_bootstrap_interval_and_defaults():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 2))
    y = x @ [1.5, -0.5] + 0.2 + rng.normal(scale=0.2, size=40)
    m = ps.TheilSen(compute_inference=True, ci_method="bootstrap", n_bootstrap=200).fit(x, y)
    assert m.ci_method == "bootstrap"
    assert 2 <= m.bootstrap_replicates <= 200
    lo, hi = m.conf_interval_lower, m.conf_interval_upper
    assert np.all(lo < m.coefficients) and np.all(m.coefficients < hi)
    assert m.std_errors is not None and np.all(m.std_errors > 0)
    b_lo, b_hi = m.intercept_conf_interval
    assert b_lo < m.intercept < b_hi
    plain = ps.TheilSen().fit(x, y)
    assert plain.ci_method is None and plain.conf_interval_lower is None
    with pytest.raises(ValueError, match="ci_method"):
        ps.TheilSen(ci_method="nope")


# ============================================================================
# GLMM Satterthwaite / vcov / random-effect SEs
# ============================================================================


def _mm_fit(satterthwaite=True):
    x = np.c_[REF["MM_X1"], REF["MM_X2"]]
    group = [int(g) for g in REF["MM_G"]]
    return ps.GLMM.gaussian(satterthwaite=satterthwaite, tol=1e-10).fit(x, REF["MM_Y"], group)


def test_glmm_satterthwaite_matches_lmertest():
    m = _mm_fit()
    close(m.fixed_effects, REF["MM_FIXEF"], 1e-5, "fixef")
    close(m.satterthwaite_df, REF["MM_DF"], 1e-3, "df")
    inf = m.inference(ddf="satterthwaite")
    close(inf["std_errors"], REF["MM_SE"], 1e-5, "se")
    close(inf["statistics"], REF["MM_T"], 1e-5, "t")
    close(inf["df"], REF["MM_DF"], 1e-3, "inference df")
    close(inf["p_values"], REF["MM_P"], 1e-4, "p")
    w = m.inference()  # Wald
    assert w["df"] is None
    close(w["std_errors"], REF["MM_SE"], 1e-5, "wald se")


def test_glmm_vcov_and_random_effect_se_match_lme4():
    m = _mm_fit(satterthwaite=False)
    assert m.satterthwaite_df is None
    close(m.vcov, np.array(REF["MM_VCOV"]).reshape(3, 3), 1e-5, "vcov")
    close(m.random_effects, REF["MM_RANEF"], 1e-5, "ranef")
    close(m.random_effects_se, REF["MM_RANEF_SE"], 1e-5, "ranef se")
    assert m.random_effects_se_matrix.shape == (8, 1)
    close(m.random_effects_se_matrix[:, 0], REF["MM_RANEF_SE"], 1e-5, "se matrix")
    with pytest.raises(ValueError):
        m.inference(ddf="satterthwaite")
    with pytest.raises(ValueError, match="ddf"):
        m.inference(ddf="kenward-roger")


# ============================================================================
# Bayesian credible intervals / predict_std
# ============================================================================

BV = rs.load("bayesian_validation.rs")


def _flat(name, n, p):
    return np.array(BV[name]).reshape(n, p)


def test_bayesian_ridge_credible_intervals_and_predict_std_match_sklearn():
    x = _flat("X_BR_FLAT", BV["N_BR"], BV["P_BR"])
    m = ps.BayesianRidge().fit(x, np.array(BV["Y_BR"]))
    xq = _flat("X_QUERY_BR_FLAT", BV["N_QUERY_BR"], BV["P_BR"])
    close(m.predict(xq), BV["EXPECTED_PRED_BR"], 1e-6, "pred")
    close(m.predict_std(xq), BV["EXPECTED_STD_BR"], 1e-6, "std")
    ci = m.credible_intervals(0.9)
    assert ci["level"] == 0.9
    close(ci["sd"], BV["EXPECTED_POST_SD_BR"], 1e-6, "sd")
    close(ci["lower"], BV["EXPECTED_CRED_LO_BR"], 1e-6, "lo")
    close(ci["upper"], BV["EXPECTED_CRED_HI_BR"], 1e-6, "hi")
    assert ci["intercept_sd"] == pytest.approx(BV["EXPECTED_INTERCEPT_SD_BR"], rel=1e-6)
    close(
        ci["intercept_interval"],
        [BV["EXPECTED_INTERCEPT_CRED_LO_BR"], BV["EXPECTED_INTERCEPT_CRED_HI_BR"]],
        1e-6,
        "b0",
    )


def test_ard_credible_intervals_and_predict_std_match_sklearn():
    x = _flat("X_ARD_FLAT", BV["N_ARD"], BV["P_ARD"])
    m = ps.ARD().fit(x, np.array(BV["Y_ARD"]))
    xq = _flat("X_QUERY_ARD_FLAT", BV["N_QUERY_ARD"], BV["P_ARD"])
    close(m.predict_std(xq), BV["EXPECTED_STD_ARD"], 1e-6, "std")
    ci = m.credible_intervals(0.9)
    close(ci["sd"], BV["EXPECTED_POST_SD_ARD"], 1e-6, "sd")
    close(ci["lower"], BV["EXPECTED_CRED_LO_ARD"], 1e-6, "lo")
    close(ci["upper"], BV["EXPECTED_CRED_HI_ARD"], 1e-6, "hi")
    with pytest.raises(ValueError, match="level"):
        m.credible_intervals(1.0)
    with pytest.raises(ValueError, match="columns"):
        m.predict_std(xq[:, :2])


# ============================================================================
# PSpline lambda
# ============================================================================

PSP = rs.load("r_validation_pspline.rs")


@pytest.mark.parametrize(
    "kwargs,tag",
    [
        ({"n_basis": 12}, "GCV_K12_STATS"),
        ({"n_basis": 20, "penalty_order": 3}, "GCV_K20_M3_STATS"),
    ],
)
def test_pspline_gcv_lambda_matches_mgcv_sp(kwargs, tag):
    x = np.array(PSP["X"])[:, None]
    m = ps.PSpline(**kwargs).fit(x, np.array(PSP["Y"]))
    stats = PSP[tag]
    close([m.edf, m.sigma2], stats[:2], 1e-6, "edf / sigma2")
    close([m.lambda_], stats[3:], 1e-3, "lambda (mgcv sp)")


def test_pspline_fixed_lambda_is_reported():
    x = np.array(PSP["X"])[:, None]
    m = ps.PSpline(n_basis=12, lambda_=2.0).fit(x, np.array(PSP["Y"]))
    assert m.lambda_ == 2.0
