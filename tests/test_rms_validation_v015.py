"""v0.15.0 rms toolkit, phase 2d: resampling validation — ``rms_validate``
(``validate``), ``rms_calibrate`` (``calibrate``), ``rms_calibrate_cph``
(``calibrate.cph``, KM) and ``rms_bootcov`` (``bootcov``).

References are the byte-identical, sha256-pinned anofox-regression v0.12.2
fixtures ``validate_validation.rs``, ``calibrate_cph_validation.rs`` and
``bootcov_validation.rs`` (rms 8.1.1). They emit R's resample indices, which
the tests replay through ``indices=`` / ``perm=``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest

from tests.fixtures import rs_fixture as rs

FILES = [
    "tests/fixtures/validate_validation.rs",
    "tests/fixtures/bootcov_validation.rs",
    "tests/fixtures/calibrate_cph_validation.rs",
    "tests/r_scripts/generate_validate_validation.R",
    "tests/r_scripts/generate_bootcov_validation.R",
    "tests/r_scripts/generate_calibrate_cph_validation.R",
]

VA = rs.load("validate_validation.rs")
BC = rs.load("bootcov_validation.rs")
CC = rs.load("calibrate_cph_validation.rs")


def _close(got, want, tol, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    both_nan = np.isnan(got) & np.isnan(want)
    ok = both_nan | (np.abs(got - want) <= tol * (1.0 + np.abs(want)))
    assert np.all(ok), (what, got, want)


def _samples(flat, n):
    return [list(map(int, flat[i : i + n])) for i in range(0, len(flat), n)]


@pytest.fixture(scope="module")
def vdata():
    return pl.DataFrame(
        {"x1": VA["X1"], "x2": VA["X2"], "x3": VA["X3"], "yb": VA["YB"], "yc": VA["YC"]}
    )


def _one(df, expr):
    return df.select(expr.alias("r"))["r"][0]


@pytest.mark.parametrize("name", FILES)
def test_fixtures_are_pinned(name):
    assert rs.sha256(name.split("/")[-1]) == rs.SHA256[name]


def _check_table(v, want_flat, tol, what):
    want = np.asarray(want_flat).reshape(len(v["index"]), 6)
    _close(v["original"], want[:, 0], tol, f"{what} orig")
    _close(v["training"], want[:, 1], tol, f"{what} train")
    _close(v["test"], want[:, 2], tol, f"{what} test")
    _close(v["optimism"], want[:, 3], tol * 10, f"{what} opt")
    _close(v["corrected"], want[:, 4], tol, f"{what} corr")
    assert v["n"] == [int(k) for k in want[:, 5]]


@pytest.mark.parametrize(
    ("case", "method", "key"),
    [
        ("BOOT", "boot", "BOOT_IDX"),
        ("CV", "crossvalidation", "CV_PERM"),
        ("632", ".632", "P632_IDX"),
    ],
)
@pytest.mark.parametrize("model", ["LRM", "OLS"])
def test_rms_validate_matches_rms(vdata, case, method, key, model):
    n = vdata.height
    kw = (
        {"perm": VA[key], "B": 10}
        if method == "crossvalidation"
        else {"indices": _samples(VA[key], n)}
    )
    f = "yb ~ x1 + x2 + x3" if model == "LRM" else "yc ~ x1 + x2 + x3"
    m = "logistic" if model == "LRM" else "ols"
    v = _one(vdata, ps.rms_validate(f, model=m, method=method, **kw))
    if model == "LRM":
        assert v["index"][:4] == ["Dxy", "R2", "Intercept", "Slope"]
    else:
        assert v["index"] == ["R-square", "MSE", "g", "Intercept", "Slope"]
    _check_table(v, VA[f"{model}_{case}"], 1e-5 if model == "LRM" else 1e-9, f"{model} {case}")
    assert v["failed"] == 0 and v["n_observations"] == n


@pytest.mark.parametrize(
    ("model", "grid"), [("LRM", None), ("OLS", None), ("LRM", "GRID"), ("OLS", "GRID")]
)
def test_rms_calibrate_matches_rms(vdata, model, grid):
    f = "yb ~ x1 + x2 + x3" if model == "LRM" else "yc ~ x1 + x2 + x3"
    m = "logistic" if model == "LRM" else "ols"
    idx = _samples(VA["BOOT_IDX"], vdata.height)
    predy = VA[f"PREDY_{model}_GRID"] if grid else None
    c = _one(vdata, ps.rms_calibrate(f, model=m, indices=idx, predy=predy))
    k = f"CAL_{model}_GRID" if grid else f"CAL_{model}"
    _close(c["predy"], VA[f"{k}_PREDY"], 1e-8, "predy")
    _close(c["calibrated_orig"], VA[f"{k}_ORIG"], 1e-7, "orig")
    _close(c["calibrated_corrected"], VA[f"{k}_CORR"], 1e-6, "corr")
    _close(c["optimism"], VA[f"{k}_OPT"], 1e-5, "opt")
    assert c["n"] == [int(v) for v in VA[f"{k}_N"]]
    _close(
        [c["mean_abs_error"], c["mean_squared_error"], c["quantile90_abs_error"]],
        VA[f"{k}_ERR"],
        1e-6,
        "errors",
    )


def test_rms_calibrate_cph_matches_rms():
    x = np.asarray(CC["X"]).reshape(-1, 3)
    df = pl.DataFrame(
        {"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "time": CC["TIME"], "event": CC["EVENT"]}
    )
    u, m = CC["U_M"]
    out = _one(
        df,
        ps.rms_calibrate_cph(
            "time",
            "event",
            "~ x1 + x2 + x3",
            u=u,
            m=int(m),
            indices=_samples(CC["BOOT_IDX"], df.height),
        ),
    )
    want = np.asarray(CC["CAL"]).reshape(-1, 10)
    for k, name in enumerate(
        [
            "index_orig",
            "training",
            "test",
            "optimism",
            "corrected",
            "n",
            "mean_predicted",
            "km",
            "km_corrected",
            "std_err",
        ]
    ):
        _close(out[name], want[:, k], 1e-9, name)
    assert out["n_observations"] == df.height
    cut = _one(
        df,
        ps.rms_calibrate_cph(
            "time", "event", "~ x1 + x2 + x3", u=u, cuts=[0.0, 0.5, 0.75, 1.0], B=20
        ),
    )
    assert cut["cuts"] == [0.0, 0.5, 0.75, 1.0] and cut["n"] == [20, 20, 20]


@pytest.fixture(scope="module")
def bdata():
    return pl.DataFrame({"x1": BC["X1"], "x2": BC["X2"], "y": BC["Y"], "id": BC["ID"]})


def test_rms_bootcov_matches_rms(bdata):
    idx = _samples(BC["BOOT_IDX"], bdata.height)
    b = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", model="logistic", indices=idx))
    _close(np.asarray(b["vcov"]).ravel(), BC["BOOT_VAR"], 1e-4, "vcov")
    q = np.asarray(BC["BOOT_Q"]).reshape(3, 2)
    _close(b["lower"], q[:, 0], 1e-5, "lower")
    _close(b["upper"], q[:, 1], 1e-5, "upper")
    _close(b["se"], np.sqrt(np.diag(np.asarray(b["vcov"]))), 1e-12)
    assert b["failed"] == 0 and len(b["coefficients"]) == 3
    rows, lens, at = BC["CL_ROWS"], BC["CL_LENS"], 0
    cl = []
    for ln in lens:
        cl.append([int(r) for r in rows[at : at + int(ln)]])
        at += int(ln)
    c = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", model="logistic", indices=cl))
    _close(np.asarray(c["vcov"]).ravel(), BC["CL_VAR"], 1e-4, "cluster vcov")


def test_rms_bootcov_seeded_and_cluster(bdata):
    a = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", model="logistic", B=60, seed=3))
    b = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", model="logistic", B=60, seed=3))
    assert a["vcov"] == b["vcov"]
    c = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", model="logistic", B=60, cluster="id"))
    assert len(c["se"]) == 3 and all(s > 0 for s in c["se"])
    o = _one(bdata, ps.rms_bootcov("y ~ x1 + x2", B=40, level=0.9))
    assert all(lo < hi for lo, hi in zip(o["lower"], o["upper"]))


def test_seeded_validate_and_groups(vdata):
    df = pl.concat([vdata.with_columns(s=pl.lit("a")), vdata.with_columns(s=pl.lit("b"))])
    out = df.group_by("s").agg(ps.rms_validate("yc ~ x1 + x2 + x3", B=20).alias("v")).sort("s")
    v = out["v"].struct.field("corrected").to_list()
    _close(v[0], v[1], 1e-12)
    cv = _one(vdata, ps.rms_validate("yc ~ x1 + x2 + x3", method="crossvalidation", B=5))
    assert cv["n"][0] == 5
    p = _one(vdata, ps.rms_calibrate("yb ~ x1 + x2 + x3", model="logistic", method=".632", B=40))
    assert len(p["predy"]) > 0


@pytest.mark.parametrize(
    "build",
    [
        lambda: ps.rms_validate("yc ~ x1", method="jackknife"),  # type: ignore[arg-type]
        lambda: ps.rms_validate("yc ~ x1", B=0),
        lambda: ps.rms_validate("yc ~ x1", seed=-1),
        lambda: ps.rms_validate("yc ~ x1", method="crossvalidation", indices=[[0]]),
        lambda: ps.rms_validate("yc ~ x1", perm=[0, 1]),
        lambda: ps.rms_validate("yc ~ x1", model="probit"),  # type: ignore[arg-type]
        lambda: ps.rms_validate("~ x1"),
        lambda: ps.rms_calibrate_cph("t", "e", "~ x1", u=0),
        lambda: ps.rms_calibrate_cph("t", "e", "~ x1", u=5, m=0),
        lambda: ps.rms_bootcov("yc ~ x1", level=1.0),
    ],
)
def test_validation_argument_errors(build):
    with pytest.raises(ValueError):
        build()


def test_validation_type_and_compute_errors(vdata):
    with pytest.raises(TypeError):
        ps.rms_validate(5)  # type: ignore[arg-type]
    with pytest.raises(pl.exceptions.ComputeError):
        vdata.select(ps.rms_validate("yc ~ x1 + x2", model="logistic"))
    with pytest.raises(pl.exceptions.ComputeError):
        vdata.select(ps.rms_bootcov("yc ~ x1", indices=[[0, 999]]))
