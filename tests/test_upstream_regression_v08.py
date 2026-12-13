"""Behaviour pinned by the anofox-regression 0.5.22 -> 0.8.0 upgrade.

* lmDynamic enumerates all 2^p predictor subsets since 0.8 and errors beyond
  ``max_models``; the default follows upstream (4096), so p <= 12 works
  without tuning (it was 64, which failed from p = 7).
* The IRLS PyModels (NegativeBinomial, Probit, Cloglog, Tweedie) default to
  ``tol=1e-8``, upstream's and R ``glm.control``'s epsilon, so a PyModel and
  its expression converge to the same point.
* PenalizedGLM ``vcov`` carries the dispersion exactly once (upstream adds it
  since 0.8; the wrapper no longer scales it again).
"""

import re

import numpy as np
import polars as pl
import polars_statistics as ps
import pytest


def _xy(p: int, n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    y = x @ np.arange(1, p + 1) + rng.normal(size=n)
    return x, y


@pytest.mark.parametrize("p", [7, 10])
def test_lm_dynamic_default_handles_many_predictors(p):
    x, y = _xy(p)
    model = ps.LmDynamic().fit(x, y)
    assert len(model.coefficients) == p
    df = pl.DataFrame({"y": y, **{f"x{j}": x[:, j] for j in range(p)}})
    out = df.select(ps.lm_dynamic("y", *[f"x{j}" for j in range(p)]).alias("m"))
    assert out["m"].struct.field("coefficients")[0].len() == p


def test_lm_dynamic_max_models_still_enforced():
    x, y = _xy(7)
    with pytest.raises(Exception, match="max_models"):
        ps.LmDynamic(max_models=64).fit(x, y)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ps.NegativeBinomial(theta=2.0, estimate_theta=False),
        lambda: ps.Probit(),
        lambda: ps.Cloglog(),
        lambda: ps.Tweedie(),
    ],
)
def test_irls_pymodels_default_tolerance_is_1e8(factory):
    # inspect.signature() cannot read PyO3 classes on Python 3.9; parse the
    # text signature PyO3 attaches instead.
    sig = type(factory()).__text_signature__
    match = re.search(r"\btol=([^,)]+)", sig)
    assert match is not None, sig
    assert float(match.group(1)) == 1e-8


def test_penalized_glm_vcov_dispersion_applied_once():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(150, 2))
    y = rng.gamma(shape=2.0, scale=np.exp(0.3 + x @ [0.4, -0.2]) / 2.0)
    model = ps.PenalizedGLM(family="gamma", tol=1e-10).fit(x, y)
    se_from_vcov = np.sqrt(np.diag(model.vcov))
    np.testing.assert_allclose(se_from_vcov[1:], model.std_errors, rtol=1e-12)
    assert model.model_info["model_type"] == "glm"
