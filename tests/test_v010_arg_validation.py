"""Argument validation of expression builders added in 0.10.0.

These checks run eagerly in Python when the expression is built, before any
data is touched, so each test only needs the builder call.
"""

from __future__ import annotations

import polars as pl
import polars_statistics as ps
import pytest
from polars_statistics.exprs.regression import _term_label


def test_cvm_test_2sample_rejects_unknown_method():
    with pytest.raises(ValueError, match="'auto', 'exact' or 'asymptotic'"):
        ps.cvm_test_2sample("x", "y", method="permutation")


@pytest.mark.parametrize("samples", [(), ("a",)])
def test_ad_test_ksamp_needs_two_samples(samples):
    with pytest.raises(ValueError, match="at least two samples"):
        ps.ad_test_ksamp(*samples)


@pytest.mark.parametrize("fn", [ps.ljung_box, ps.box_pierce])
@pytest.mark.parametrize("lag", [0, -3])
def test_portmanteau_rejects_non_positive_lag(fn, lag):
    with pytest.raises(ValueError, match="lag must be >= 1"):
        fn("x", lag=lag)


def test_durbin_watson_test_rejects_unknown_alternative():
    with pytest.raises(ValueError, match="'greater', 'less' or 'two-sided'"):
        ps.durbin_watson_test("e", "t", alternative="both")


def test_anova_table_needs_an_x_column():
    with pytest.raises(ValueError, match="at least one x column"):
        ps.anova_table("y")


def test_anova_table_rejects_unknown_type():
    with pytest.raises(ValueError, match="anova_type must be 'I' or 'II'"):
        ps.anova_table("y", "x1", anova_type="III")


def test_term_label_falls_back_for_multi_output_expressions():
    assert _term_label("x1", 0) == "x1"
    assert _term_label(pl.col("x2") * 2, 1) == "x2"
    # a regex / wildcard selection has no single output name
    assert _term_label(pl.col("^x.*$"), 3) == "x3"
    assert _term_label(pl.all(), 0) == "x0"


def test_anova_table_labels_expression_terms_by_output_name():
    df = pl.DataFrame(
        {
            "y": [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "x2": [0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4],
        }
    )
    tab = df.select(ps.anova_table("y", pl.col("x1"), pl.col("x2").alias("noise")).alias("a"))
    assert tab["a"][0]["term"] == ["x1", "noise"]
