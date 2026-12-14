"""Regression tests for the post-0.10.0 fixes.

* deterministic field order of ``summary()`` / ``to_dict()`` / ``__repr__``
* ``PSpline`` accepting a 1-D ``x``
* bootstrap classes exposing their parameters
* real defaults in the ``LmDynamic`` text signature
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import polars_statistics as ps
import pytest

# ---------------------------------------------------------------------------
# 1. Deterministic field order across processes
# ---------------------------------------------------------------------------

_RENDER_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import polars_statistics as ps

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 3, size=(60, 2))
    y_pos = np.exp(0.5 + 0.3 * x[:, 0]) * rng.gamma(2.0, 0.5, 60)
    y_lin = 1.0 + x @ np.array([2.0, -1.0]) + rng.normal(0, 0.1, 60)
    y_bin = (rng.uniform(size=60) < 1 / (1 + np.exp(-(x[:, 0] - 1.5)))).astype(float)

    objs = [
        ps.Gamma().fit(x, y_pos),
        ps.OLS().fit(x, y_lin),
        ps.Ridge().fit(x, y_lin),
        ps.Poisson().fit(x, np.round(y_pos)),
        ps.Logistic().fit(x, y_bin),
        ps.StationaryBootstrap(5.0, seed=1),
        ps.MomentAccumulator(2),
        ps.TTestInd().fit(y_lin[:30], y_lin[30:]),
    ]
    for o in objs:
        print(repr(o))
        print(o.summary())
        print(list(o.to_dict()))
    """
)


def _render(seed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=seed)
    proc = subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_summary_and_to_dict_order_identical_across_processes():
    outputs = {_render(seed) for seed in ("0", "1", "12345")}
    assert len(outputs) == 1, "summary/to_dict/repr output differs between processes"


def test_field_order_is_documented_order():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 2))
    y_pos = np.exp(0.2 * x[:, 0]) * rng.gamma(2.0, 0.5, 40)
    model = ps.Gamma().fit(x, y_pos)
    keys = list(model.to_dict())
    # headline coefficient table first, bulky arrays / metadata last
    assert keys[0] == "coefficients"
    assert keys.index("std_errors") < keys.index("p_values") < keys.index("intercept")
    assert keys.index("intercept") < keys.index("aic") < keys.index("bic")
    assert keys[-1] == "model_info"
    # summary() lists the same fields in the same order
    summary_keys = [ln.split(":")[0] for ln in model.summary().splitlines()[3:] if ln]
    assert summary_keys == keys


# ---------------------------------------------------------------------------
# 2. PSpline accepts a 1-D x
# ---------------------------------------------------------------------------


def test_pspline_accepts_1d_x():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(0, 10, 120))
    y = np.sin(x) + rng.normal(0, 0.1, 120)

    m1 = ps.PSpline().fit(x, y)
    m2 = ps.PSpline().fit(x.reshape(-1, 1), y)
    np.testing.assert_allclose(m1.predict(x), m2.predict(x.reshape(-1, 1)))
    np.testing.assert_allclose(m1.predict(x.reshape(-1, 1)), m2.predict(x))
    assert m1.score(x, y) == pytest.approx(m2.score(x.reshape(-1, 1), y))
    assert m1.edf == pytest.approx(m2.edf)


def test_pspline_bad_x_raises_clear_errors():
    y = np.arange(10.0)
    with pytest.raises(TypeError, match=r"\(n_samples,\) or \(n_samples, 1\)"):
        ps.PSpline().fit(np.zeros((2, 5, 1)), y)
    with pytest.raises(TypeError, match="float64"):
        ps.PSpline().fit(np.arange(10), y)  # int64
    with pytest.raises(ValueError, match="single-column"):
        ps.PSpline().fit(np.zeros((10, 2)), y)
    m = ps.PSpline().fit(np.linspace(0, 1, 30), np.linspace(0, 1, 30) ** 2)
    with pytest.raises(TypeError, match=r"\(n_samples, 1\)"):
        m.predict([0.5])


# ---------------------------------------------------------------------------
# 3. Bootstrap classes expose their parameters
# ---------------------------------------------------------------------------


def test_stationary_bootstrap_params():
    b = ps.StationaryBootstrap(4.5, seed=7)
    assert b.expected_block_length == 4.5
    assert b.seed == 7
    assert b.to_dict() == {"expected_block_length": 4.5, "seed": 7}
    assert repr(b) == "StationaryBootstrap(expected_block_length=4.5, seed=7)"
    assert "expected_block_length" in b.summary() and "seed" in b.summary()


@pytest.mark.parametrize("cls", [ps.CircularBlockBootstrap, ps.MovingBlockBootstrap])
def test_block_bootstrap_params(cls):
    b = cls(3)
    assert b.block_length == 3
    assert b.seed is None
    assert b.to_dict() == {"block_length": 3, "seed": None}
    assert repr(b) == f"{cls.__name__}(block_length=3, seed=None)"
    assert "block_length" in b.summary()
    # sampling still works and is unaffected by the new state
    assert cls(3, seed=1).sample(np.arange(20.0)).shape == (20,)


# ---------------------------------------------------------------------------
# 4. Real defaults in text signatures
# ---------------------------------------------------------------------------


def test_lm_dynamic_none_still_accepted():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 2))
    y = x @ np.array([1.0, -1.0]) + rng.normal(0, 0.1, 40)
    m = ps.LmDynamic(lowess_span=None, max_models=None).fit(x, y)
    assert m.is_fitted()


@pytest.mark.skipif(sys.version_info < (3, 10), reason="abi3 3.9: no __text_signature__")
@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (ps.LmDynamic, ("lowess_span=0.3", "max_models=4096")),
        (ps.LogisticRegression, ('penalty="l2"',)),
    ],
)
def test_text_signature_has_real_defaults(cls, expected):
    sig = cls.__text_signature__
    if sig is None:
        pytest.skip("text signature unavailable on this build")
    assert "..." not in sig
    for part in expected:
        assert part in sig
