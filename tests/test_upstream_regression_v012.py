"""Behaviour pinned by the anofox-regression 0.8.0 -> 0.12.2 upgrade.

Since upstream 0.8 the default ``NaAction`` omits rows with NaN, as R's
``na.omit``: a PyModel fit on data with NaN uses the complete cases (it used
to raise for OLS / GLMs and return NaN coefficients for Ridge). Infinite values
are still an error.
"""

import numpy as np
import polars_statistics as ps
import pytest


def _xy_with_nan():
    x = np.c_[np.arange(10.0)]
    y = 2.0 * x[:, 0] + 1.0
    x[3, 0] = np.nan
    return x, y


@pytest.mark.parametrize("cls", [ps.OLS, ps.Ridge])
def test_pymodel_fit_omits_nan_rows(cls):
    x, y = _xy_with_nan()
    model = cls().fit(x, y)
    if hasattr(model, "n_observations"):
        assert model.n_observations == 9
    assert np.all(np.isfinite(model.coefficients))
    pred = model.predict(x)
    assert np.isnan(pred[3])
    assert np.all(np.isfinite(np.delete(pred, 3)))


def test_ols_nan_omitted_matches_complete_case_fit():
    x, y = _xy_with_nan()
    keep = ~np.isnan(x[:, 0])
    a = ps.OLS().fit(x, y)
    b = ps.OLS().fit(x[keep], y[keep])
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=1e-12)
    assert a.intercept == pytest.approx(b.intercept, rel=1e-12)
    assert len(a.residuals) == keep.sum()


def test_pymodel_fit_still_rejects_infinite_input():
    x, y = _xy_with_nan()
    x[3, 0] = np.inf
    with pytest.raises(ValueError):
        ps.OLS().fit(x, y)
