"""v0.14.0 rms toolkit, phase 1: regression-spline bases (R-F10), formula spline
terms and the ``Terms`` structure, Box–Cox / smearing / areg (R-F15).

References are the byte-identical, sha256-pinned anofox-regression v0.12.2
fixtures: ``rcs_validation.rs`` (Hmisc::rcspline.eval, rcspline.restate,
rms::rcs, rms::lsp), ``spline_transformer_validation.rs`` (scikit-learn
SplineTransformer), ``transform_validation.rs`` (MASS::boxcox,
Hmisc::smearingEst) and ``areg_validation.rs`` (Hmisc::areg).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

from tests.fixtures import rs_fixture as rs

FILES = {
    "rcs_validation.rs": "tests/fixtures/rcs_validation.rs",
    "spline_transformer_validation.rs": "tests/fixtures/spline_transformer_validation.rs",
    "transform_validation.rs": "tests/fixtures/transform_validation.rs",
    "areg_validation.rs": "tests/fixtures/areg_validation.rs",
    "generate_rcs_validation.R": "tests/r_scripts/generate_rcs_validation.R",
    "generate_transform_validation.R": "tests/r_scripts/generate_transform_validation.R",
    "generate_areg_validation.R": "tests/r_scripts/generate_areg_validation.R",
}

RCS = rs.load("rcs_validation.rs")
SPL = rs.load("spline_transformer_validation.rs")
TR = rs.load("transform_validation.rs")
AR = rs.load("areg_validation.rs")


def _close(got, want, tol):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape
    assert np.all(np.abs(got - want) <= tol * (1.0 + np.abs(want))), (got, want)


@pytest.mark.parametrize("name", sorted(FILES))
def test_fixtures_are_pinned(name):
    assert rs.sha256(name) == rs.SHA256[FILES[name]]


# ---------------------------------------------------------------------------
# rcs / lsp
# ---------------------------------------------------------------------------

DATASETS = ["SMALL", "LARGE", "TIEDLOW", "TIEDBOTH", "FEWU", "INTS"]


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("nk", [3, 4, 5, 6, 7])
def test_rcs_knots_match_rcspline_eval(ds, nk):
    x = RCS[f"X_{ds}"]
    want = RCS[f"KNOTS_{ds}_{nk}"]
    df = pl.DataFrame({"x": x})
    if not want:
        with pytest.raises(pl.exceptions.ComputeError):
            df.select(ps.rcs_knots("x", nk))
        return
    got = df.select(ps.rcs_knots("x", nk))["x"][0].to_list()
    _close(got, want, 1e-14)


@pytest.mark.parametrize("norm", [0, 1, 2])
def test_rcs_basis_matches_rcspline_eval_every_norm(norm):
    df = pl.DataFrame({"x": RCS["X_SMALL"]})
    out = df.select(ps.rcs("x", 5, norm=norm).struct.unnest())
    assert out.columns == ["x", "x'", "x''", "x'''"]
    _close(out.to_numpy().ravel(), RCS[f"BASIS_SMALL_5_NORM{norm}"], 1e-12)


def test_rcs_basis_matches_rms_rcs_and_explicit_knots():
    df = pl.DataFrame({"x": RCS["X_LARGE"]})
    out = df.select(ps.rcs("x", 4).struct.unnest()).to_numpy().ravel()
    _close(out, RCS["RMS_RCS_LARGE_4"], 1e-12)
    knots = RCS["RMS_RCS_LARGE_4_KNOTS"]
    again = df.select(ps.rcs("x", knots=knots).struct.unnest()).to_numpy().ravel()
    _close(again, RCS["RMS_RCS_LARGE_4"], 1e-12)


def test_rcs_restate_matches_rcspline_restate():
    coef = RCS["RESTATE_COEF_IN"]
    r = ps.rcs_restate(RCS["KNOTS_SMALL_5"], coef[1:], intercept=coef[0])
    got = [r["intercept"], r["linear"], *r["cubic"]]
    _close(got, RCS["RESTATE_COEF_OUT"], 1e-12)


def test_lsp_matches_rms_lsp():
    df = pl.DataFrame({"x": RCS["X_SMALL"]})
    out = df.select(ps.lsp("x", RCS["LSP_KNOTS"]).struct.unnest())
    assert out.columns == ["x", "x'", "x''", "x'''"]
    _close(out.to_numpy().ravel(), RCS["LSP_SMALL"], 1e-14)


def test_rcs_too_few_distinct_values_raises():
    # FEWU has 6 distinct values: R places only 4 knots for nk=5.
    df = pl.DataFrame({"x": RCS["X_FEWU"]})
    with pytest.raises(pl.exceptions.ComputeError, match="n_knots=4"):
        df.select(ps.rcs("x", 5))
    assert df.select(ps.rcs("x", 4).struct.unnest()).width == 3


def test_rcs_nulls_and_per_group_knots():
    x = list(RCS["X_LARGE"][:120])
    df = pl.DataFrame({"g": ["a"] * 60 + ["b"] * 60, "x": [None, *x[1:]]})
    out = df.select(ps.rcs("x", 4).struct.unnest())
    assert out.row(0) == (None, None, None)
    per_group = df.select(ps.rcs("x", 4).over("g").struct.unnest())
    b = df.filter(pl.col("g") == "b").select(ps.rcs("x", 4).struct.unnest())
    _close(per_group[60:].to_numpy(), b.to_numpy(), 1e-14)
    knots = df.group_by("g", maintain_order=True).agg(ps.rcs_knots("x", 4))
    assert knots.height == 2


def test_rcs_argument_validation():
    with pytest.raises(ValueError):
        ps.rcs("x", 2)
    with pytest.raises(ValueError):
        ps.rcs("x", knots=[1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        ps.rcs("x", norm=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ps.lsp("x", [])


# ---------------------------------------------------------------------------
# B-splines (scikit-learn SplineTransformer)
# ---------------------------------------------------------------------------


def _bspline_case(n_knots, degree, knots_code, extrap, bias):
    train = pl.DataFrame({"x": SPL["X_TRAIN"]})
    if knots_code == 2:
        base = list(SPL["EXPLICIT_KNOTS"])
    else:
        placement = "uniform" if knots_code == 0 else "quantile"
        base = train.select(ps.bspline_knots("x", n_knots, knot_placement=placement))["x"][0]
        base = base.to_list()
    q = list(SPL["X_QUERY"])
    if extrap == "error":
        # as upstream: keep the query values inside the base knots, pad with lo
        lo, hi = base[0], base[-1]
        inside = [v for v in q if lo <= v <= hi]
        q = inside + [lo] * (len(q) - len(inside))
    expr = ps.bspline(
        "x", degree=degree, knots=base, extrapolation=extrap, include_bias=bias
    )
    return pl.DataFrame({"x": q}).select(expr.struct.unnest())


def test_bspline_matches_sklearn_spline_transformer():
    cases = SPL["CASES"]
    assert len(cases) > 100
    for n_knots, degree, knots_code, extrap, bias, n_cols, want in cases:
        if extrap == "periodic" and degree >= n_knots:
            continue
        out = _bspline_case(n_knots, degree, knots_code, extrap, bias)
        assert out.width == n_cols, (n_knots, degree, knots_code, extrap, bias)
        _close(out.to_numpy().ravel(), want, 1e-12)


def test_bspline_data_knots_and_names():
    df = pl.DataFrame({"x": SPL["X_TRAIN"]})
    out = df.select(ps.bspline("x", 5, 3).struct.unnest())
    assert out.columns == [f"x_sp_{j}" for j in range(7)]
    np.testing.assert_allclose(out.to_numpy().sum(axis=1), 1.0, atol=1e-12)
    assert df.select(ps.bspline("x", 5, 3, include_bias=False).struct.unnest()).width == 6
    with pytest.raises(ValueError):
        ps.bspline("x", knots=[1.0, 1.0])
    with pytest.raises(ValueError):
        ps.bspline("x", extrapolation="nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Formula terms and Terms
# ---------------------------------------------------------------------------


def _spline_frame(n=200, seed=3):
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 80, n)
    dose = rng.uniform(0, 3, n)
    sex = rng.integers(0, 2, n).astype(float)
    y = np.sin(age / 10) + 0.5 * np.maximum(dose - 1, 0) + 0.3 * sex + rng.normal(0, 0.1, n)
    return pl.DataFrame({"y": y, "age": age, "dose": dose, "sex": sex})


def test_formula_rcs_equals_explicit_basis():
    df = _spline_frame()
    f = df.select(ps.ols_formula("y ~ rcs(age, 4) + sex").alias("m"))["m"][0]
    b = df.select(ps.rcs("age", 4).struct.unnest())
    m = df.select(ps.ols("y", *[pl.lit(b[c]) for c in b.columns], "sex").alias("m"))["m"][0]
    np.testing.assert_allclose(f["coefficients"], m["coefficients"], rtol=1e-10)
    assert len(f["coefficients"]) == 4


@pytest.mark.parametrize(
    "formula, n_coef",
    [
        ("y ~ rcs(age, 3)", 2),
        ("y ~ rcs(age, c(30, 45, 60, 70))", 3),
        ("y ~ rcs(age, nk=5, norm=0) + sex", 5),
        ("y ~ lsp(dose, c(1, 2)) + sex", 4),
        ("y ~ lsp(dose, 1)", 2),
        ("y ~ bs(age, 5) + sex", 7),
        ("y ~ bs(age, 4, 2, extrapolation='linear')", 4),
        ("y ~ bs(age, knots=[20, 40, 60, 80])", 5),
    ],
)
def test_formula_spline_terms_in_builders(formula, n_coef):
    df = _spline_frame()
    for builder in (ps.ols_formula, ps.ridge_formula, ps.wls_formula):
        kwargs = {"weights": "sex"} if builder is ps.wls_formula else {}
        if builder is ps.wls_formula:
            df2 = df.with_columns(pl.lit(1.0).alias("sex"))
            out = df2.select(builder(formula, **kwargs).alias("m"))["m"][0]
        else:
            out = df.select(builder(formula).alias("m"))["m"][0]
        assert len(out["coefficients"]) == n_coef, (builder.__name__, formula)


def test_formula_spline_group_by_places_knots_per_group():
    df = pl.concat([_spline_frame(seed=1), _spline_frame(seed=2)]).with_columns(
        pl.Series("g", ["a"] * 200 + ["b"] * 200)
    )
    out = df.group_by("g", maintain_order=True).agg(ps.ols_formula("y ~ rcs(age, 4)").alias("m"))
    b = df.filter(pl.col("g") == "b").select(ps.ols_formula("y ~ rcs(age, 4)").alias("m"))
    np.testing.assert_allclose(
        out["m"][1]["coefficients"], b["m"][0]["coefficients"], rtol=1e-10
    )


def test_formula_logistic_with_spline():
    df = _spline_frame().with_columns((pl.col("y") > pl.col("y").median()).cast(pl.Float64))
    out = df.select(ps.logistic_formula("y ~ rcs(age, 4) + sex").alias("m"))["m"][0]
    assert len(out["coefficients"]) == 4


@pytest.mark.parametrize(
    "bad",
    [
        "y ~ rcs(age, 4) * sex * bmi",
        "y ~ lsp(dose)",
        "y ~ rcs(age, foo=3)",
        "y ~ rcs(age, 4.5)",
        "y ~ rcs(1, 4)",
    ],
)
def test_formula_spline_errors(bad):
    with pytest.raises(ValueError):
        ps.ols_formula(bad)


def test_terms_structure():
    t = ps.Terms.from_formula("y ~ rcs(age, 4) + sex + lsp(dose, c(1, 2)) + age:sex")
    assert t.response == "y"
    assert t.names == ["age", "sex", "dose", "age:sex"]
    assert t["age"].columns == (0, 1, 2)
    assert t["age"].nonlinear_columns == (1, 2)
    assert t["age"].kind == "rcs" and t["age"].options == {"n_knots": 4}
    assert t["sex"].columns == (3,) and not t["sex"].is_nonlinear
    assert t["dose"].column_names == ("dose", "dose'", "dose''")
    assert t["dose"].nonlinear_columns == (5, 6)
    assert t["age:sex"].kind == "interaction" and t["age:sex"].columns == (7,)
    assert t.n_columns == len(t.exprs) == len(t.column_names) == len(t.nonlinear)
    d = t.to_dicts()[3]
    assert d["interaction_of"] == ["age", "sex"]
    assert "age" in t and "nope" not in t
    with pytest.raises(KeyError):
        t["nope"]


def test_terms_poly_and_duplicates_and_one_sided():
    t = ps.terms("~ poly(age, 3) + I(age^2)")
    assert t.response is None
    assert t["age"].nonlinear == (False, True, True)
    assert t["I(age^2)"].kind == "transform"
    # a repeated term is kept once (as in R); two terms with one name raise
    assert ps.terms("y ~ a * b + a").names == ["a", "b", "a:b"]
    with pytest.raises(ValueError, match="duplicate"):
        ps.terms("y ~ x + rcs(x, 4)")


def test_terms_design_and_anova_kwargs_with_anova_table():
    df = _spline_frame()
    t = ps.terms("y ~ rcs(age, 4) + sex")
    design = t.design(df)
    assert design.columns == ["age", "age'", "age''", "sex"]
    kw = t.anova_kwargs()
    assert kw == {"terms": [[0, 1, 2], [3]], "term_names": ["age", "sex"]}
    tab = df.select(ps.anova_table(t.response, *t.exprs, **kw).alias("a"))["a"][0]
    assert list(tab["term"]) == ["age", "sex"]
    assert list(tab["df"]) == [3, 1]
    assert "rcs: 3 col, 2 nonlinear" in repr(t)


# ---------------------------------------------------------------------------
# Box–Cox and smearing
# ---------------------------------------------------------------------------


def _transform_frame():
    x = np.asarray(TR["X"]).reshape(-1, 2)
    return pl.DataFrame({"y": TR["Y"], "x1": x[:, 0], "x2": x[:, 1]})


def test_box_cox_profile_matches_mass():
    bc = _transform_frame().select(ps.box_cox("y", "x1", "x2").alias("b"))["b"][0]
    _close(bc["log_likelihood"], TR["BC_GRID_LOGLIK"], 1e-12)
    _close([bc["lambda"]], [TR["BC_MLE"][0]], 1e-7)
    _close([bc["max_log_likelihood"]], [TR["BC_MLE"][1]], 1e-12)
    _close([bc["ci_lower"], bc["ci_upper"]], TR["BC_MLE"][2:], 1e-9)
    assert bc["n_observations"] == 120
    assert len(bc["lambdas"]) == 41


def test_box_cox_small_lambda_and_no_intercept():
    df = _transform_frame()
    bc = df.select(ps.box_cox("y", "x1", "x2", lambdas=[-0.015, 0.0, 0.01]).alias("b"))["b"][0]
    _close(bc["log_likelihood"], TR["BC_SMALL"], 1e-12)
    df1 = df.with_columns(pl.lit(1.0).alias("one"))
    bc0 = df1.select(
        ps.box_cox("y", "x1", "x2", "one", lambdas=[0.3, 0.5], add_intercept=False).alias("b")
    )["b"][0]
    _close(bc0["log_likelihood"], TR["BC_NOINT_CHECK"], 1e-12)


def test_box_cox_transform_and_inverse_round_trip():
    df = pl.DataFrame({"y": [0.5, 1.0, 2.0, 10.0]})
    for lam in (-0.5, 0.0, 0.3, 1.0):
        out = df.select(ps.box_cox_inverse(ps.box_cox_transform("y", lam), lam))
        np.testing.assert_allclose(out.to_series().to_numpy(), df["y"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        df.select(ps.box_cox_transform("y", 0.5)).to_series().to_numpy(),
        (np.sqrt(df["y"].to_numpy()) - 1) / 0.5,
    )
    nan = pl.DataFrame({"z": [-3.0]}).select(ps.box_cox_inverse("z", 0.5)).item()
    assert np.isnan(nan)


def _ols_lp_resid(df, gy):
    x = np.column_stack([np.ones(df.height), df["x1"].to_numpy(), df["x2"].to_numpy()])
    beta, *_ = np.linalg.lstsq(x, gy, rcond=None)
    lp = x @ beta
    return lp, gy - lp


@pytest.mark.parametrize(
    "statistic, key, q",
    [("mean", "SM_MEAN", 0.5), ("median", "SM_MEDIAN", 0.5), ("quantile", "SM_Q90", 0.9),
     ("fitted", "SM_FITTED", 0.5)],
)
def test_smearing_sqrt_matches_smearing_est(statistic, key, q):
    df = _transform_frame()
    lp, r = _ols_lp_resid(df, np.sqrt(df["y"].to_numpy()))
    _close(lp[:6], TR["SM_LP"], 1e-10)
    frame = pl.DataFrame({"lp": [*lp[:6], *([None] * (len(r) - 6))], "r": r})
    est = frame.select(
        ps.smearing_estimate("lp", "r", "sqrt", statistic=statistic, q=q)
    ).to_series()
    _close(est[:6].to_numpy(), TR[key], 1e-10)
    assert est[6:].null_count() == len(r) - 6


def test_smearing_log_and_box_cox_match_smearing_est():
    df = _transform_frame()
    y = df["y"].to_numpy()
    lp, r = _ols_lp_resid(df, np.log(y))
    est = pl.DataFrame({"lp": lp, "r": r}).select(ps.smearing_estimate("lp", "r")).to_series()
    _close(est[:6].to_numpy(), TR["SM_LOG_MEAN"], 1e-10)
    lam = 0.3
    lp, r = _ols_lp_resid(df, (y**lam - 1) / lam)
    est = pl.DataFrame({"lp": lp, "r": r}).select(
        ps.smearing_estimate("lp", "r", "box_cox", lambda_=lam)
    ).to_series()
    _close(est[:6].to_numpy(), TR["SM_BC_MEAN"], 1e-10)
    with pytest.raises(ValueError):
        ps.smearing_estimate("lp", "r", "cube")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# areg
# ---------------------------------------------------------------------------


def _areg_xy():
    return np.asarray(AR["X"]).reshape(-1, 3), np.asarray(AR["Y"])


def test_areg_class_smooth_response_matches_hmisc():
    x, y = _areg_xy()
    f = ps.Areg(nk=4, x_types=["s", "s", "c"]).fit(x, y)
    _close(f.x_coefficients, AR["S_XCOEF"], 1e-8)
    _close(f.y_coefficients, AR["S_YCOEF"], 1e-8)
    _close([f.r_squared, f.mad, f.med], AR["S_STATS"], 1e-8)
    _close(f.transformed_y, AR["S_TY"], 1e-8)
    _close(f.linear_predictors, AR["S_LP"], 1e-8)
    _close(f.transformed_x.ravel(), AR["S_TX"], 1e-8)
    _close(f.residuals, np.asarray(AR["S_TY"]) - np.asarray(AR["S_LP"]), 1e-8)
    assert f.x_df == [3, 3, 2] and f.y_df == 3
    _close(f.y_knots, AR["S_YKNOTS"], 1e-12)
    _close(f.transform_y(np.asarray(AR["S_YTRANS_AT"])), AR["S_YTRANS"], 1e-8)
    _close(f.inverse_y(np.asarray(AR["S_LP"][:8])), AR["S_YINV"], 1e-8)
    _close(f.predict(x), AR["S_LP"], 1e-8)
    assert [b["type"] for b in f.x_bases()] == ["s", "s", "c"]


def test_areg_class_linear_response_and_bootstrap():
    x, y = _areg_xy()
    f = ps.Areg(nk=5, x_types=["s", "l", "c"], y_type="l").fit(x, y)
    _close(f.x_coefficients, AR["L_XCOEF"], 1e-8)
    _close([f.r_squared, f.mad, f.med], AR["L_STATS"], 1e-8)
    _close(f.linear_predictors, AR["L_LP"], 1e-8)
    assert f.x_df == [4, 1, 2]
    s = ps.Areg(nk=4, x_types=["s", "s", "c"]).fit(x, y)
    n = len(y)
    idx = np.asarray(AR["BOOT_IDX"], dtype=np.int64).reshape(-1, n)
    b = s.bootstrap([list(map(int, r)) for r in idx])
    got = [b[k] for k in ("r2_optimism", "r2_corrected", "mad_optimism", "mad_corrected",
                          "med_optimism", "med_corrected")]
    _close(got, AR["BOOT_STATS"], 1e-8)
    seeded = s.bootstrap(n_boot=5, seed=1)
    assert seeded == s.bootstrap(n_boot=5, seed=1)
    with pytest.raises(ValueError):
        s.bootstrap([[n]])


def test_areg_expression_matches_class():
    x, y = _areg_xy()
    df = pl.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1], "g": x[:, 2]})
    a = df.select(ps.areg("y", "x1", "x2", "g", x_types=["s", "s", "c"]).alias("a"))["a"][0]
    _close(a["x_coefficients"], AR["S_XCOEF"], 1e-8)
    _close(a["y_coefficients"], AR["S_YCOEF"], 1e-8)
    _close([a["r_squared"], a["mad"], a["med"]], AR["S_STATS"], 1e-8)
    _close(a["y_knots"], AR["S_YKNOTS"], 1e-12)
    assert list(a["x_df"]) == [3, 3, 2] and a["y_df"] == 3 and a["n_observations"] == 150


def test_areg_errors():
    with pytest.raises(ValueError):
        ps.Areg(y_type="q")
    with pytest.raises(RuntimeError):
        ps.Areg().r_squared  # noqa: B018
    with pytest.raises(ValueError):
        ps.areg("y")
    with pytest.raises(ValueError):
        ps.areg("y", "x", x_types=["s", "s"])


# ---------------------------------------------------------------------------
# Argument validation and the Terms accessors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: ps.rcs("x", knots=[1.0, float("nan"), 2.0]),
        lambda: ps.rcs("x", fractied=1.5),
        lambda: ps.bspline("x", knots=[1.0]),
        lambda: ps.bspline("x", knots=[1.0, 1.0, 2.0]),
        lambda: ps.bspline("x", n_knots=1),
        lambda: ps.bspline("x", degree=-1),
        lambda: ps.bspline("x", knot_placement="random"),  # type: ignore[arg-type]
        lambda: ps.bspline("x", extrapolation="mirror"),  # type: ignore[arg-type]
        lambda: ps.box_cox_transform("y", float("inf")),
        lambda: ps.box_cox("y", "x", conf_level=1.0),
        lambda: ps.box_cox("y", "x", lambdas=[]),
        lambda: ps.smearing_estimate("lp", "r", "cube"),  # type: ignore[arg-type]
        lambda: ps.smearing_estimate("lp", "r", statistic="mode"),  # type: ignore[arg-type]
        lambda: ps.smearing_estimate("lp", "r", statistic="quantile", q=1.5),
        lambda: ps.areg("y", "x", nk=2),
        lambda: ps.areg("y", "x", x_types=["q"]),
    ],
)
def test_spline_and_transform_argument_validation(build):
    with pytest.raises(ValueError):
        build()


def test_basis_name_falls_back_for_unnamed_input():
    from polars_statistics.exprs.splines import _basis_name

    assert _basis_name(pl.all()) == "x"
    assert _basis_name(pl.col("age")) == "age"


@pytest.mark.parametrize(
    "bad",
    [
        "rcs(age, c(1, a, 3))",
        "rcs(age, foo)",
        "rcs(age, 4",
        "rcs(age, n_knots=4, 1)",
        "rcs(age, 4, 5)",
        "lsp(age, c(1), c(2))",
        "bs(age, 5, 3, 1)",
    ],
)
def test_parse_spline_term_errors(bad):
    from polars_statistics.formula.parser import parse_spline_term

    with pytest.raises(ValueError):
        parse_spline_term(bad)


def test_parse_spline_term_bool_and_string_arguments():
    from polars_statistics.formula.parser import parse_spline_term

    t = parse_spline_term("bs(x, 5, include_bias=TRUE, extrapolation='linear')")
    assert t.options["include_bias"] is True and t.options["extrapolation"] == "linear"
    t = parse_spline_term("bs(x, 5, include_bias=F)")
    assert t.options["include_bias"] is False


def test_unknown_term_type_raises():
    from polars_statistics.formula.expander import _expand_single_term
    from polars_statistics.formula.model_terms import _describe

    with pytest.raises(TypeError):
        _describe(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _expand_single_term(object())  # type: ignore[arg-type]


def test_terms_accessors_and_bspline_columns():
    t = ps.terms("y ~ rcs(age, 4) + bs(dose, 5)")
    assert len(t) == 2
    assert [i.name for i in t] == [i.name for i in t.terms] == ["age", "dose"]
    assert t.columns("age") == (0, 1, 2)
    assert t.nonlinear_columns("age") == (1, 2)
    # every B-spline column is nonlinear
    assert t.nonlinear_columns("dose") == t.columns("dose")
