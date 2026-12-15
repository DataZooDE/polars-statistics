"""Univariate drift (v0.13.0, audit family S-E): anofox-statistics 0.10.1 ``drift``.

Reference values come from ``tests/fixtures/drift_reference.csv``, a byte-identical,
sha256-pinned copy of the upstream fixture ``R/data/drift_reference.csv`` at tag
v0.10.1 (generator ``R/generate_drift_refs.R``: philentropy, transport, ``prop.test``,
``chisq.test``, twosamples and scipy). The case layout follows the upstream test file
``tests/tdd_drift.rs``:

* ``num`` = (in_x, in_y) with ``binning="auto"`` (Sturges, 8 bins); ``cat`` =
  (in_xc, in_yc) integer codes; ``q10`` = (in_x, in_y) with 10 quantile bins;
  ``tie_q5`` = (in_xt, in_yt) with 5 quantile bins; ``tie_cat`` = (in_xt, in_yt) with
  one bin per value.
* ``col_<name>`` / ``ks_<name>_two.sided_auto`` / ``ad_<name>`` / ``cvm_<name>`` /
  ``wass_<name>`` for the numeric cases main (in_x, in_y), tie (in_xt, in_yt), large
  (in_xl, in_yl) and close (in_xs, in_ys).
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = "drift_reference.csv"
SHA256 = "e55d9726496c04363957439efe457328a887e9958594f2090a9ae756cef7a6db"


def _load() -> dict[tuple[str, str], list[float]]:
    out = {}
    with open(FIXTURES / FIXTURE, newline="") as fh:
        for row in csv.DictReader(fh):
            out[(row["case"], row["key"])] = [
                math.nan if v in ("NA", "NaN") else float(v) for v in row["values"].split()
            ]
    return out


REF = _load()


def ref(case: str, key: str) -> list[float]:
    return REF[(case, key)]


def ref1(case: str, key: str) -> float:
    return ref(case, key)[0]


def data(key: str) -> list[float]:
    return ref("data", key)


NUM_CASES = {
    "main": ("in_x", "in_y"),
    "tie": ("in_xt", "in_yt"),
    "large": ("in_xl", "in_yl"),
    "close": ("in_xs", "in_ys"),
}

BINNING_CASES = {
    "num": ("in_x", "in_y", "auto", 10),
    "cat": ("in_xc", "in_yc", "auto", 10),
    "q10": ("in_x", "in_y", "quantile", 10),
    "tie_q5": ("in_xt", "in_yt", "quantile", 5),
    "tie_cat": ("in_xt", "in_yt", "categorical", 10),
}


def frame(r: list, c: list) -> pl.DataFrame:
    """Two columns padded with nulls to a common length."""
    n = max(len(r), len(c))
    return pl.DataFrame(
        {"r": list(r) + [None] * (n - len(r)), "c": list(c) + [None] * (n - len(c))}
    )


def run(expr: pl.Expr, r: list, c: list) -> dict:
    return frame(r, c).select(expr.alias("o")).unnest("o").row(0, named=True)


def labels(v: list[float]) -> list[str]:
    return [f"level{int(x)}" for x in v]


def close(got: float, want: float, tol: float = 1e-10) -> None:
    assert got == pytest.approx(want, rel=tol, abs=tol)


def test_fixture_is_pinned():
    digest = hashlib.sha256((FIXTURES / FIXTURE).read_bytes()).hexdigest()
    assert digest == SHA256


# =============================================================================
# Binned divergences against R
# =============================================================================


@pytest.mark.parametrize("name", list(BINNING_CASES))
def test_binned_proportions_match_r(name):
    xk, yk, binning, n_bins = BINNING_CASES[name]
    out = run(
        ps.binned_proportions("r", "c", binning=binning, n_bins=n_bins), data(xk), data(yk)
    )
    np.testing.assert_allclose(out["reference"], ref(f"bins_{name}", "p"), atol=1e-15)
    np.testing.assert_allclose(out["current"], ref(f"bins_{name}", "q"), atol=1e-15)
    if binning == "quantile" or name == "num":
        assert out["labels"] == []
    else:
        assert len(out["labels"]) == len(out["reference"])


@pytest.mark.parametrize("name", list(BINNING_CASES))
def test_psi_kl_js_match_r(name):
    xk, yk, binning, n_bins = BINNING_CASES[name]
    x, y = data(xk), data(yk)
    kw = {"binning": binning, "n_bins": n_bins}
    p = run(ps.psi("r", "c", **kw), x, y)
    close(p["statistic"], ref1(f"psi_{name}", "statistic"))
    assert (p["n_reference"], p["n_current"]) == (len(x), len(y))
    assert math.isnan(p["divergence"])
    k = run(ps.kl_divergence("r", "c", **kw), x, y)
    close(k["statistic"], ref1(f"kl_{name}", "statistic"))
    k2 = run(ps.kl_divergence("r", "c", base=2, **kw), x, y)
    close(k2["statistic"], ref1(f"kl_{name}", "statistic_log2"))
    for eps in (0.001, 0.01):
        key = f"statistic_eps{eps}"
        close(run(ps.psi("r", "c", zero_fill=eps, **kw), x, y)["statistic"], ref1(f"psi_{name}", key))
        close(
            run(ps.kl_divergence("r", "c", zero_fill=eps, **kw), x, y)["statistic"],
            ref1(f"kl_{name}", key),
        )
    j = run(ps.jensen_shannon("r", "c", **kw), x, y)
    close(j["statistic"], ref1(f"js_{name}", "statistic"))
    close(j["divergence"], ref1(f"js_{name}", "divergence"), 1e-12)
    j2 = run(ps.jensen_shannon("r", "c", base=2, **kw), x, y)
    close(j2["statistic"], ref1(f"js_{name}", "statistic_log2"))
    close(j2["divergence"], ref1(f"js_{name}", "divergence_log2"), 1e-12)


@pytest.mark.parametrize("name", ["cat", "q10", "tie_q5", "tie_cat"])
def test_hellinger_matches_r(name):
    xk, yk, binning, n_bins = BINNING_CASES[name]
    out = run(ps.hellinger("r", "c", binning=binning, n_bins=n_bins), data(xk), data(yk))
    close(out["statistic"], ref1(f"hellinger_{name}", "statistic"))


def test_hellinger_auto_bins_match_r():
    x, y = data("in_x"), data("in_y")
    for binning in ("auto", "sturges"):
        close(run(ps.hellinger("r", "c", binning=binning), x, y)["statistic"], ref1("hellinger_num", "statistic"))
    out = run(ps.hellinger("r", "c"), data("in_xt"), data("in_yt"))
    assert out["n_bins"] == ref1("hellinger_auto_tie", "n_bins")
    close(out["statistic"], ref1("hellinger_auto_tie", "statistic"))
    for binning, case in (("auto", "hellinger_auto_tiel"), ("sturges", "hellinger_sturges_tiel")):
        out = run(ps.hellinger("r", "c", binning=binning), data("in_xtl"), data("in_ytl"))
        assert out["n_bins"] == ref1(case, "n_bins")
        close(out["statistic"], ref1(case, "statistic"))


def test_label_samples_match_numeric_codes():
    xc, yc = data("in_xc"), data("in_yc")
    lx, ly = labels(xc), labels(yc)
    for f, case in (
        (ps.psi, "psi_cat"),
        (ps.kl_divergence, "kl_cat"),
        (ps.jensen_shannon, "js_cat"),
        (ps.hellinger, "hellinger_cat"),
    ):
        out = run(f("r", "c"), lx, ly)
        close(out["statistic"], ref1(case, "statistic"))
        assert out["n_bins"] == 5
    cat = frame(lx, ly).with_columns(pl.all().cast(pl.Categorical))
    out = cat.select(ps.psi("r", "c", categorical=True).alias("o")).unnest("o").row(0, named=True)
    close(out["statistic"], ref1("psi_cat", "statistic"))
    # Integer codes as labels
    out = run(ps.psi("r", "c", categorical=True), xc, yc)
    close(out["statistic"], ref1("psi_cat", "statistic"))


def test_from_proportions():
    p, q = ref("bins_cat", "p"), ref("bins_cat", "q")
    df = pl.DataFrame({"p": p, "q": q})
    out = df.select(ps.psi("p", "q", proportions=True).alias("o")).unnest("o").row(0, named=True)
    close(out["statistic"], ref1("psi_cat", "statistic"))
    assert out["n_bins"] == 5 and out["n_reference"] is None
    out = df.select(ps.jensen_shannon("p", "q", base=2, proportions=True).alias("o")).unnest("o")
    close(out["divergence"][0], ref1("js_cat", "divergence_log2"), 1e-12)
    out = df.select(ps.kl_divergence("p", "q", proportions=True).alias("o")).unnest("o")
    close(out["statistic"][0], ref1("kl_cat", "statistic"))
    out = df.select(ps.hellinger("p", "q", proportions=True).alias("o")).unnest("o")
    close(out["statistic"][0], ref1("hellinger_cat", "statistic"))


# =============================================================================
# Category drift tests against R
# =============================================================================


@pytest.mark.parametrize("name,keys", [("cat", ("in_xc", "in_yc")), ("tie", ("in_xt", "in_yt"))])
def test_tvd_matches_r(name, keys):
    x, y = data(keys[0]), data(keys[1])
    out = run(ps.tvd_test("r", "c", seed=7), x, y)
    close(out["statistic"], ref1(f"tvd_{name}", "statistic"), 1e-14)
    assert out["n_categories"] == ref1(f"tvd_{name}", "n_categories")
    assert out["n_permutations"] == 1000
    e = ref1(f"tvd_{name}", "p_value_mc")
    se = math.sqrt(e * (1 - e) / 1000 + e * (1 - e) / 100000)
    assert abs(out["p_value"] - e) < 4 * se + 2e-3
    # A fixed seed is reproducible; labels agree with numeric codes.
    assert run(ps.tvd_test("r", "c", seed=7), x, y) == out


@pytest.mark.parametrize(
    "name,keys",
    [("bin", ("in_xb", "in_yb")), ("cat", ("in_xc", "in_yc")), ("tie", ("in_xt", "in_yt"))],
)
def test_drift_z_test_matches_prop_test(name, keys):
    x, y = data(keys[0]), data(keys[1])
    for alt in ("two-sided", "less", "greater"):
        out = run(ps.drift_z_test("r", "c", alternative=alt), x, y)
        close(out["statistic"], ref1(f"z_{name}", "statistic"), 1e-12)
        close(out["p_value"], ref1(f"z_{name}", f"p_value_{alt.replace('-', '.')}"))
        est = ref(f"z_{name}", "estimate")
        close(out["estimate_reference"], est[0], 1e-15)
        close(out["estimate_current"], est[1], 1e-15)


@pytest.mark.parametrize("name", ["rev", "mod", "bin", "main"])
def test_gof_drift_matches_r(name):
    x, y = ref(f"gof_{name}", "in_x"), ref(f"gof_{name}", "in_y")
    for f, key in ((ps.chisq_drift, "chisq"), (ps.g_drift, "g")):
        for r, c in ((x, y), (labels(x), labels(y))):
            out = run(f("r", "c"), r, c)
            stat = ref1(f"gof_{name}", f"{key}_statistic")
            if math.isinf(stat):
                assert math.isinf(out["statistic"])
            else:
                close(out["statistic"], stat, 1e-12)
            close(out["p_value"], ref1(f"gof_{name}", f"{key}_p_value"), 1e-11)
            assert out["df"] == ref1(f"gof_{name}", "df")
            np.testing.assert_allclose(out["expected"], ref(f"gof_{name}", "expected"), atol=1e-12)
            assert len(out["categories"]) == len(out["expected"]) == len(out["residuals"])


def test_gof_categories_sorted():
    out = run(ps.chisq_drift("r", "c"), [2.0, 10.0, 2.0, -0.0], [10.0, 0.0, 2.0])
    assert out["categories"] == ["0", "2", "10"]


# =============================================================================
# column_drift against R, evidently's defaults, dataset_drift
# =============================================================================


@pytest.mark.parametrize("name", list(NUM_CASES))
def test_column_drift_scores_match_r(name):
    x, y = (data(k) for k in NUM_CASES[name])

    def score(test):
        return run(ps.column_drift("r", "c", test=test, seed=7), x, y)["score"]

    close(score("ks"), ref1(f"ks_{name}_two.sided_auto", "p_value"))
    close(score("anderson"), ref1(f"ad_{name}", "p_value_v2"))
    close(score("cramer_von_mises"), ref1(f"cvm_{name}", "p_value"))
    close(score("mannw"), ref1(f"col_{name}", "mannw"))
    close(score("t_test"), ref1(f"col_{name}", "t_test"))
    close(score("ed"), ref1(f"col_{name}", "ed"))
    close(score("wasserstein"), ref1(f"wass_{name}", "distance_normed"))
    close(run(ps.energy_distance_1d("r", "c"), x, y)["distance"], ref1(f"col_{name}", "ed"))
    bw = frame(x, y).select(ps.empirical_mmd_bandwidth("r").alias("o")).unnest("o")
    close(bw["bandwidth"][0], ref1(f"col_{name}", "mmd_sigma"))


def test_column_drift_divergence_scores_match_r():
    x, y = data("in_x"), data("in_y")

    def score(test, r=x, c=y):
        return run(ps.column_drift("r", "c", test=test, seed=1), r, c)["score"]

    close(score("es"), ref1("es_main", "p_value"))
    close(score("psi"), ref1("psi_num", "statistic"))
    close(score("kl_div"), ref1("kl_num", "statistic"))
    close(score("jensenshannon"), ref1("js_num", "statistic"))
    close(score("hellinger"), ref1("hellinger_auto_num", "statistic"))
    lx, ly = labels(data("in_xc")), labels(data("in_yc"))
    close(score("psi", lx, ly), ref1("psi_cat", "statistic"))
    close(score("z", lx, ly), ref1("z_cat", "p_value_two.sided"))
    close(score("chisquare", lx, ly), ref1("gof_main", "chisq_p_value"))
    close(score("g_test", lx, ly), ref1("gof_main", "g_p_value"))
    assert score("tvd", lx, ly) == score("TVD", data("in_xc"), data("in_yc"))


@pytest.mark.parametrize("name", ["odd", "zero"])
def test_empirical_mmd_bandwidth_edge_cases(name):
    df = pl.DataFrame({"x": ref(f"col_{name}", "in_x")})
    out = df.select(ps.empirical_mmd_bandwidth("x").alias("o")).unnest("o")
    close(out["bandwidth"][0], ref1(f"col_{name}", "mmd_sigma"))


def test_column_drift_empirical_mmd_p_value():
    x, y = data("in_x"), data("in_y")
    out = run(ps.column_drift("r", "c", test="empirical_mmd", n_permutations=4000, seed=11), x, y)
    assert abs(out["score"] - ref1("col_main", "mmd_p_value_mc")) < 0.03


def test_column_drift_defaults_follow_evidently():
    x, y = data("in_x"), data("in_y")
    out = run(ps.column_drift("r", "c"), x, y)
    assert (out["test"], out["threshold"]) == ("ks", 0.05)
    close(out["score"], ref1("ks_main_two.sided_auto", "p_value"))
    assert out["drifted"] is False  # p = 0.0575 > 0.05
    assert run(ps.column_drift("r", "c"), data("in_xc"), data("in_yc"))["test"] == "chisquare"
    assert run(ps.column_drift("r", "c"), data("in_xb"), data("in_yb"))["test"] == "z"
    lx, ly = labels(data("in_xc")), labels(data("in_yc"))
    assert run(ps.column_drift("r", "c"), lx, ly)["test"] == "chisquare"
    big = [float(i % 7) for i in range(1001)]
    assert run(ps.column_drift("r", "c"), big, [1.0, 2.0])["test"] == "wasserstein"
    big5 = [float(i % 5) for i in range(1001)]
    assert run(ps.column_drift("r", "c"), big5, [1.0])["test"] == "jensenshannon"
    out = run(ps.column_drift("r", "c", test="wasserstein", threshold=0.5), x, y)
    assert out["threshold"] == 0.5 and out["drifted"] is False


def test_column_drift_fisher_exact():
    from scipy.stats import fisher_exact

    xb, yb = data("in_xb"), data("in_yb")
    s1, s2 = int(sum(xb)), int(sum(yb))
    p = fisher_exact([[len(xb) - s1, s1], [len(yb) - s2, s2]])[1]
    close(run(ps.column_drift("r", "c", test="fisher_exact"), xb, yb)["score"], p)


def test_column_drift_rejects_numeric_test_on_labels():
    with pytest.raises(pl.exceptions.ComputeError, match="does not apply"):
        run(ps.column_drift("r", "c", test="ks"), ["a", "b"], ["a"])


def test_dataset_drift():
    df = pl.DataFrame({"d": [True, False, False, None]})
    out = df.select(ps.dataset_drift("d").alias("o")).unnest("o").row(0, named=True)
    assert (out["n_columns"], out["n_drifted"], out["dataset_drift"]) == (3, 1, False)
    close(out["share_drifted"], 1 / 3)
    out = df.select(ps.dataset_drift("d", drift_share=0.3).alias("o")).unnest("o")
    assert out["dataset_drift"][0] is True
    empty = pl.DataFrame({"d": [None]}, schema={"d": pl.Boolean})
    out = empty.select(ps.dataset_drift("d").alias("o")).unnest("o").row(0, named=True)
    assert math.isnan(out["share_drifted"]) and out["dataset_drift"] is None


# =============================================================================
# Layouts: long form, group_by, over, drift_report
# =============================================================================


def long_frame() -> pl.DataFrame:
    x, y = data("in_x"), data("in_y")
    xc, yc = data("in_xc"), data("in_yc")
    return pl.DataFrame(
        {
            "feature": ["a"] * (len(x) + len(y)) + ["b"] * (len(xc) + len(yc)),
            "value": x + y + xc + yc,
            "period": ["ref"] * len(x) + ["cur"] * len(y) + ["ref"] * len(xc) + ["cur"] * len(yc),
        }
    )


def test_long_form_group_by_matches_wide():
    df = long_frame()
    out = (
        df.group_by("feature", maintain_order=True)
        .agg(
            ps.psi("value", is_reference=pl.col("period") == "ref").alias("psi"),
            ps.column_drift("value", is_reference=pl.col("period") == "ref").alias("d"),
        )
        .with_columns(
            psi=pl.col("psi").struct.field("statistic"), test=pl.col("d").struct.field("test")
        )
    )
    close(out["psi"][0], ref1("psi_num", "statistic"))
    close(out["psi"][1], ref1("psi_cat", "statistic"))
    assert out["test"].to_list() == ["ks", "chisquare"]


def test_over_broadcasts():
    df = long_frame().with_columns(is_ref=pl.col("period") == "ref")
    out = df.with_columns(
        h=ps.hellinger("value", is_reference="is_ref").over("feature").struct.field("statistic")
    )
    by = out.group_by("feature", maintain_order=True).agg(pl.col("h").first())
    close(by["h"][1], ref1("hellinger_cat", "statistic"))


def test_drift_report():
    rng = np.random.default_rng(3)
    ref_df = pl.DataFrame(
        {
            "x": rng.normal(size=200),
            "g": rng.choice(["a", "b", "c"], size=200),
            "e": rng.choice(["u", "v"], size=200),
        }
    ).with_columns(pl.col("e").cast(pl.Categorical))
    cur_df = pl.DataFrame(
        {
            "x": rng.normal(1.0, size=150),
            "g": rng.choice(["a", "b", "c"], size=150, p=[0.7, 0.2, 0.1]),
            "e": rng.choice(["u", "v"], size=150),
        }
    ).with_columns(pl.col("e").cast(pl.Categorical))
    rep = ps.drift_report(ref_df, cur_df.lazy())
    assert rep.columns == ["column", "test", "score", "threshold", "drifted"]
    assert rep["column"].to_list() == ["x", "g", "e"]
    assert rep["test"].to_list() == ["ks", "chisquare", "z"]
    assert rep["drifted"].to_list()[:2] == [True, True]
    d = rep.select(ps.dataset_drift("drifted").alias("d")).unnest("d")
    assert d["dataset_drift"][0] is True
    rep = ps.drift_report(ref_df, cur_df, ["g"], test="psi")
    assert rep["test"].to_list() == ["psi"]
    with pytest.raises(ValueError, match="missing"):
        ps.drift_report(ref_df, cur_df, ["nope"])


# =============================================================================
# Invalid data and arguments
# =============================================================================


def test_invalid_data_gives_nan():
    df = pl.DataFrame({"r": [None, None], "c": [1.0, 2.0]}, schema={"r": pl.Float64, "c": pl.Float64})
    for f in (ps.psi, ps.kl_divergence, ps.jensen_shannon, ps.hellinger):
        assert math.isnan(df.select(f("r", "c").alias("o")).unnest("o")["statistic"][0])
    for f in (ps.tvd_test, ps.drift_z_test, ps.chisq_drift, ps.g_drift):
        assert math.isnan(df.select(f("r", "c").alias("o")).unnest("o")["p_value"][0])
    out = df.select(ps.column_drift("r", "c").alias("o")).unnest("o").row(0, named=True)
    assert math.isnan(out["score"]) and out["drifted"] is None and out["test"] is None
    out = df.select(ps.binned_proportions("r", "c").alias("o")).unnest("o").row(0, named=True)
    assert out["reference"] == []
    # NaN values are dropped like nulls
    nan = pl.DataFrame({"r": [1.0, float("nan"), 2.0], "c": [1.0, 2.0, 2.0]})
    out = nan.select(ps.psi("r", "c").alias("o")).unnest("o")
    assert out["n_reference"][0] == 2


@pytest.mark.parametrize(
    "call",
    [
        lambda: ps.psi("r", "c", binning="bogus"),
        lambda: ps.psi("r", "c", n_bins=0),
        lambda: ps.psi("r", "c", zero_fill=0.0),
        lambda: ps.psi("r", "c", zero_fill="nope"),
        lambda: ps.kl_divergence("r", "c", base=1.0),
        lambda: ps.jensen_shannon("r", "c", base=-2.0),
        lambda: ps.psi("r"),
        lambda: ps.psi("r", "c", is_reference="m"),
        lambda: ps.psi("r", is_reference="m", proportions=True),
        lambda: ps.tvd_test("r", "c", n_permutations=0),
        lambda: ps.tvd_test("r", "c", seed=-1),
        lambda: ps.drift_z_test("r", "c", alternative="two.sided"),  # type: ignore[arg-type]
        lambda: ps.column_drift("r", "c", test="kolmogorov"),
        lambda: ps.column_drift("r", "c", threshold=float("nan")),
        lambda: ps.dataset_drift("d", drift_share=1.5),
    ],
)
def test_invalid_arguments_raise(call):
    with pytest.raises(ValueError):
        call()
