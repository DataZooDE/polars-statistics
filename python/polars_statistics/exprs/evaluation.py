"""Model evaluation as Polars expressions: classification scores and curves, metric
suites and predictive accuracy indexes.

Wraps anofox-statistics 0.10.1 (``classification`` and ``metrics`` modules, validated
against scikit-learn, pROC, yardstick and evidently) and anofox-regression 0.12.2
(``diagnostics::accuracy``, validated against Hmisc / rms / survival). Where the two
crates overlap, there is one function:

* ``auc`` is the scikit-learn / pROC ROC area; with ``weights`` it is
  ``Hmisc::somers2`` (anofox-regression), so ``somers2`` has no separate name.
* ``brier_score`` is scikit-learn ``brier_score_loss``; with ``weights`` it is the
  weighted rms Brier score (anofox-regression).

Conventions
-----------
* The observed outcome comes first, the prediction second
  (``auc(y_true, y_score)``, ``concordance(y, pred)``), except the survival index
  ``rcorr_cens(time, event, pred)``, which follows ``kaplan_meier(time, event)``.
* Binary labels are boolean or numeric 0 / 1 with 1 the positive class. For any other
  encoding pass ``pos_label=``: the label column is compared with it (``y == pos_label``).
* Rows with a null label or a null / NaN score are dropped. Data that leaves a score
  undefined (no rows, one class only) gives NaN or empty lists rather than an error, so
  one bad group does not fail a ``group_by``.
* Every aggregate works in ``select``, ``group_by().agg()`` and ``over``. The
  ``auc_null_*``, ``nagelkerke_r2`` and ``r2_measures`` functions are elementwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import polars as pl
from polars.plugins import register_plugin_function

LIB = Path(__file__).parent.parent

_AVERAGES = ("binary", "macro", "micro", "weighted")


def _col(x: pl.Expr | str) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def _num(x: pl.Expr | str | float) -> pl.Expr:
    if isinstance(x, (int, float)):
        return pl.lit(float(x), dtype=pl.Float64)
    return _col(x).cast(pl.Float64)


def _binary(y: pl.Expr | str, pos_label: Any) -> pl.Expr:
    """0/1 Float64 label: ``y`` itself, or ``y == pos_label``."""
    if pos_label is None:
        return _col(y).cast(pl.Float64)
    is_pos: pl.Expr = _col(y) == pos_label
    return is_pos.cast(pl.Float64)


def _weights(weights: pl.Expr | str | None) -> pl.Expr:
    if weights is None:
        return pl.lit(None, dtype=pl.Float64)
    return _col(weights).cast(pl.Float64)


def _plugin(name: str, args: list[pl.Expr], *, elementwise: bool = False) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=args,
        returns_scalar=not elementwise,
        is_elementwise=elementwise,
    )


# =============================================================================
# Binary classification scores
# =============================================================================


def auc(
    y_true: pl.Expr | str,
    y_score: pl.Expr | str,
    pos_label: Any = None,
    weights: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Area under the ROC curve, with Somers' Dxy and the random-classifier p-value.

    Unweighted, matches scikit-learn ``roc_auc_score`` and pROC ``auc`` (trapezoidal
    rule; tied scores count one half, so the AUC equals the Mann-Whitney probability
    ``P(score_pos > score_neg) + P(tie) / 2``). With ``weights`` it is the concordance
    index of ``Hmisc::somers2(p, y, weights)`` with case weights.

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels: boolean or 0 / 1 (1 = positive class), unless ``pos_label`` is
        given.
    y_score : pl.Expr or str
        Scores; larger means more likely positive (probabilities, logits, ranks).
    pos_label : optional
        Value of ``y_true`` that marks the positive class; every other non-null value is
        negative.
    weights : pl.Expr or str, optional
        Non-negative case weights.

    Returns
    -------
    pl.Expr
        Expression returning struct{auc: f64, dxy: f64, n_pos: u32, n_neg: u32,
        p_value: f64}. ``dxy = 2 (auc - 0.5)``. ``p_value`` is the exact one-sided
        probability that a random classifier reaches at least this AUC (R
        ``pwilcox(..., lower.tail = FALSE)``, see :func:`auc_null_p_value`); it is NaN
        with ``weights``. One class only or no rows give NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1, 0, 1], "p": [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]})
    >>> df.select(ps.auc("y", "p").alias("roc")).unnest("roc")
    """
    return _plugin("pl_auc", [_binary(y_true, pos_label), _num(y_score), _weights(weights)])


def brier_score(
    y_true: pl.Expr | str,
    y_prob: pl.Expr | str,
    pos_label: Any = None,
    weights: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Brier score: mean squared difference between predicted probability and outcome.

    Unweighted, matches scikit-learn ``brier_score_loss``; with ``weights`` it is
    ``sum w (p - y)^2 / sum w`` (the ``Brier`` of ``rms::lrm``).

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels (boolean or 0 / 1, or see ``pos_label``).
    y_prob : pl.Expr or str
        Predicted probabilities of the positive class, in ``[0, 1]``.
    pos_label : optional
        Value of ``y_true`` that marks the positive class.
    weights : pl.Expr or str, optional
        Non-negative case weights.

    Returns
    -------
    pl.Expr
        Float64 expression (NaN without rows).

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, for a label other than 0 / 1 or a probability outside ``[0, 1]``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.35, 0.8]})
    >>> df.select(ps.brier_score("y", "p"))
    """
    return _plugin(
        "pl_brier_score", [_binary(y_true, pos_label), _num(y_prob), _weights(weights)]
    )


def log_loss(
    y_true: pl.Expr | str,
    y_prob: pl.Expr | str,
    pos_label: Any = None,
) -> pl.Expr:
    """
    Mean binary cross-entropy (scikit-learn ``log_loss``).

    Probabilities are clipped to ``[eps, 1 - eps]`` with ``eps`` the float64 machine
    epsilon (scikit-learn's ``eps="auto"``), so 0 and 1 give a finite loss.

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels (boolean or 0 / 1, or see ``pos_label``).
    y_prob : pl.Expr or str
        Predicted probabilities of the positive class, in ``[0, 1]``.
    pos_label : optional
        Value of ``y_true`` that marks the positive class.

    Returns
    -------
    pl.Expr
        Float64 expression (NaN without rows).

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, for a label other than 0 / 1 or a probability outside ``[0, 1]``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.35, 0.8]})
    >>> df.select(ps.log_loss("y", "p"))
    """
    return _plugin("pl_log_loss", [_binary(y_true, pos_label), _num(y_prob)])


# =============================================================================
# Curves
# =============================================================================


def roc_curve(
    y_true: pl.Expr | str,
    y_score: pl.Expr | str,
    pos_label: Any = None,
    drop_intermediate: bool = True,
) -> pl.Expr:
    """
    Receiver operating characteristic curve (scikit-learn ``roc_curve``).

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels (boolean or 0 / 1, or see ``pos_label``).
    y_score : pl.Expr or str
        Scores; larger means more likely positive.
    pos_label : optional
        Value of ``y_true`` that marks the positive class.
    drop_intermediate : bool, default True
        Drop collinear points that do not change the curve's shape (scikit-learn's
        default). ``False`` keeps one point per distinct score, as
        ``pROC::coords(roc, "all")``.

    Returns
    -------
    pl.Expr
        Expression returning struct{thresholds: list[f64], fpr: list[f64],
        tpr: list[f64]}: parallel lists by decreasing threshold, starting at
        ``(fpr, tpr) = (0, 0)`` with threshold ``+inf``. Tied scores form one point.
        One class only gives NaN rates; no rows give empty lists.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.35, 0.8]})
    >>> df.select(ps.roc_curve("y", "p").alias("roc")).unnest("roc").explode(pl.all())
    """
    return _plugin(
        "pl_roc_curve",
        [_binary(y_true, pos_label), _num(y_score), pl.lit(drop_intermediate)],
    )


def pr_curve(
    y_true: pl.Expr | str,
    y_score: pl.Expr | str,
    pos_label: Any = None,
) -> pl.Expr:
    """
    Precision-recall curve (scikit-learn ``precision_recall_curve``).

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels (boolean or 0 / 1, or see ``pos_label``).
    y_score : pl.Expr or str
        Scores; larger means more likely positive.
    pos_label : optional
        Value of ``y_true`` that marks the positive class.

    Returns
    -------
    pl.Expr
        Expression returning struct{thresholds: list[f64], precision: list[f64],
        recall: list[f64]}: one point per distinct score by increasing threshold
        (precision of ``score >= threshold``), then the end point ``(precision = 1,
        recall = 0)``. scikit-learn returns one threshold fewer; here the end point
        gets threshold ``+inf`` so the lists are parallel. No rows give empty lists.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.4, 0.35, 0.8]})
    >>> df.select(ps.pr_curve("y", "p").alias("pr")).unnest("pr").explode(pl.all())
    """
    return _plugin("pl_pr_curve", [_binary(y_true, pos_label), _num(y_score)])


def calibration_curve(
    y_true: pl.Expr | str,
    y_prob: pl.Expr | str,
    n_bins: int = 10,
    conf_level: float = 0.95,
    pos_label: Any = None,
) -> pl.Expr:
    """
    Calibration (reliability) curve with Wilson intervals per bin.

    Matches scikit-learn ``calibration_curve(strategy="uniform")``: ``[0, 1]`` is split
    into ``n_bins`` equal-width bins (bin 0 is ``[0, 1/n_bins]``, bin ``i > 0`` is
    ``(i/n_bins, (i+1)/n_bins]``) and empty bins are omitted. Each bin adds a Wilson
    score interval for the fraction of positives.

    Parameters
    ----------
    y_true : pl.Expr or str
        Binary labels (boolean or 0 / 1, or see ``pos_label``).
    y_prob : pl.Expr or str
        Predicted probabilities of the positive class, in ``[0, 1]``.
    n_bins : int, default 10
        Number of equal-width bins.
    conf_level : float, default 0.95
        Confidence level of ``ci_lower`` / ``ci_upper``.
    pos_label : optional
        Value of ``y_true`` that marks the positive class.

    Returns
    -------
    pl.Expr
        Expression returning struct{bin: list[u32], mean_pred: list[f64],
        frac_pos: list[f64], n: list[u32], ci_lower: list[f64], ci_upper: list[f64]},
        parallel lists with one entry per non-empty bin.

    Raises
    ------
    ValueError
        If ``n_bins < 1`` or ``conf_level`` is not in (0, 1).
    polars.exceptions.ComputeError
        At evaluation, for a label other than 0 / 1 or a probability outside ``[0, 1]``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [0, 0, 1, 1, 1, 0], "p": [0.1, 0.4, 0.35, 0.8, 0.9, 0.2]})
    >>> cal = df.select(ps.calibration_curve("y", "p", n_bins=5).alias("c")).unnest("c")
    >>> cal.explode(pl.all())
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must be in (0, 1), got {conf_level!r}")
    return _plugin(
        "pl_calibration_curve",
        [
            _binary(y_true, pos_label),
            _num(y_prob),
            pl.lit(n_bins, dtype=pl.UInt32),
            pl.lit(conf_level, dtype=pl.Float64),
        ],
    )


# =============================================================================
# AUC null distribution
# =============================================================================


def auc_null_quantile(
    n_pos: pl.Expr | str | int,
    n_neg: pl.Expr | str | int,
    prob: pl.Expr | str | float = 0.95,
) -> pl.Expr:
    """
    Quantile of the ROC AUC of a random classifier (elementwise).

    With scores independent of the labels, the AUC of ``n_pos`` positives and
    ``n_neg`` negatives is ``U / (n_pos n_neg)`` with ``U`` the Mann-Whitney statistic.
    Returns the smallest AUC ``a`` with ``P(AUC_random <= a) >= prob``: R
    ``qwilcox(prob, n_pos, n_neg) / (n_pos * n_neg)``, exact for
    ``n_pos * n_neg <= 10000`` and from the normal approximation beyond. Use it as the
    drift threshold of a domain classifier (evidently simulates the same quantity).

    Parameters
    ----------
    n_pos, n_neg : pl.Expr, str or int
        Class sizes (columns or scalars).
    prob : pl.Expr, str or float, default 0.95
        Probability level.

    Returns
    -------
    pl.Expr
        Float64 expression; invalid arguments (a class size of 0, ``prob`` outside
        ``[0, 1]``) give NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.select(ps.auc_null_quantile(10, 10, 0.95))  # qwilcox(0.95, 10, 10) / 100 = 0.72
    """
    return _plugin(
        "pl_auc_null_quantile", [_num(n_pos), _num(n_neg), _num(prob)], elementwise=True
    )


def auc_null_p_value(
    auc: pl.Expr | str | float,
    n_pos: pl.Expr | str | int,
    n_neg: pl.Expr | str | int,
) -> pl.Expr:
    """
    One-sided p-value of an AUC against a random classifier (elementwise).

    ``P(AUC_random >= auc)``: R ``pwilcox(ceiling(u) - 1, n_pos, n_neg,
    lower.tail = FALSE)`` with ``u = auc * n_pos * n_neg``, exact for
    ``n_pos * n_neg <= 10000`` and the continuity-corrected normal approximation
    beyond. :func:`auc` already returns this as ``p_value``.

    Parameters
    ----------
    auc : pl.Expr, str or float
        Observed AUC values.
    n_pos, n_neg : pl.Expr, str or int
        Class sizes.

    Returns
    -------
    pl.Expr
        Float64 expression; invalid arguments give NaN.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.select(ps.auc_null_p_value(1.0, 3, 4))  # 1 / choose(7, 3)
    """
    return _plugin(
        "pl_auc_null_p_value", [_num(auc), _num(n_pos), _num(n_neg)], elementwise=True
    )


# =============================================================================
# Metric suites
# =============================================================================


def confusion_matrix(y_true: pl.Expr | str, y_pred: pl.Expr | str) -> pl.Expr:
    """
    Confusion matrix of predicted against true class labels.

    Matches scikit-learn ``confusion_matrix``. Labels are read as strings (any dtype
    works, including Categorical / Enum); when every label is an integral number
    (``1``, ``2.0``, ``"3"``) or a boolean (``True`` = 1) they are compared as integers,
    otherwise as strings. Rows where either label is null are dropped.

    Parameters
    ----------
    y_true : pl.Expr or str
        True class labels.
    y_pred : pl.Expr or str
        Predicted class labels (same kind of column as ``y_true``).

    Returns
    -------
    pl.Expr
        Expression returning struct{labels: list[str], counts: list[list[u64]]}.
        ``labels`` is the sorted union of both columns (numeric order for numeric
        labels), rendered as strings; ``counts[i][j]`` is the number of rows with true
        label ``labels[i]`` predicted as ``labels[j]``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"t": ["cat", "dog", "dog", "bird"], "p": ["cat", "dog", "cat", "bird"]})
    >>> df.select(ps.confusion_matrix("t", "p").alias("cm")).unnest("cm")
    """
    return _plugin("pl_confusion_matrix", [_labels(y_true), _labels(y_pred)])


def _labels(y: pl.Expr | str) -> pl.Expr:
    """Class labels as String (so Categorical / Enum columns cross the plugin boundary)."""
    return _col(y).cast(pl.String)


def _pos_label_lit(pos_label: Any) -> pl.Expr:
    if pos_label is None:
        return pl.lit(None, dtype=pl.String)
    if isinstance(pos_label, bool):
        return pl.lit("1" if pos_label else "0", dtype=pl.String)
    if isinstance(pos_label, float) and pos_label.is_integer():
        return pl.lit(str(int(pos_label)), dtype=pl.String)
    return pl.lit(str(pos_label), dtype=pl.String)


def classification_metrics(
    y_true: pl.Expr | str,
    y_pred: pl.Expr | str,
    average: Literal["binary", "macro", "micro", "weighted"] = "macro",
    pos_label: Any = None,
    zero_division: float = 0.0,
) -> pl.Expr:
    """
    Classification metric suite of predicted against true class labels.

    Precision, recall, F1 and specificity are computed per class (one-vs-rest counts)
    and combined by ``average``, as scikit-learn ``precision_score`` /
    ``recall_score`` / ``f1_score(average=..., zero_division=...)`` and yardstick
    ``spec``. Accuracy, balanced accuracy, MCC and Cohen's kappa do not depend on
    ``average``. Labels are read as in :func:`confusion_matrix`.

    Parameters
    ----------
    y_true : pl.Expr or str
        True class labels (integers, booleans or strings).
    y_pred : pl.Expr or str
        Predicted class labels.
    average : {"binary", "macro", "micro", "weighted"}, default "macro"
        ``"binary"``: the metrics of the positive class ``pos_label`` only (two classes
        at most). ``"macro"``: unweighted mean over classes. ``"micro"``: from the
        pooled counts (precision = recall = F1 = accuracy for single-label data).
        ``"weighted"``: mean weighted by the true count of each class.
    pos_label : optional
        Positive class for ``average="binary"``. Defaults to 1 for numeric / boolean
        labels (``True`` is 1); required for string labels.
    zero_division : float, default 0.0
        Value used for a class whose precision / recall denominator is zero.

    Returns
    -------
    pl.Expr
        Expression returning struct{n: u32, accuracy: f64, precision: f64, recall: f64,
        f1: f64, specificity: f64, balanced_accuracy: f64, mcc: f64,
        cohen_kappa: f64}. No rows give NaN metrics and ``n = 0``.

    Raises
    ------
    ValueError
        If ``average`` is not one of the four names.
    polars.exceptions.ComputeError
        At evaluation, for ``"binary"`` with more than two classes or string labels
        without ``pos_label``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"t": [1, 1, 0, 0, 1], "p": [1, 0, 0, 1, 1]})
    >>> df.select(ps.classification_metrics("t", "p", average="binary").alias("m")).unnest("m")
    """
    if average not in _AVERAGES:
        raise ValueError(f"average must be one of {_AVERAGES!r}, got {average!r}")
    return _plugin(
        "pl_classification_metrics",
        [
            _labels(y_true),
            _labels(y_pred),
            pl.lit(average, dtype=pl.String),
            _pos_label_lit(pos_label),
            pl.lit(float(zero_division), dtype=pl.Float64),
        ],
    )


def regression_metrics(y_true: pl.Expr | str, y_pred: pl.Expr | str) -> pl.Expr:
    """
    Regression (point-forecast) metric suite.

    Matches scikit-learn ``mean_absolute_error``, ``mean_squared_error``,
    ``root_mean_squared_error``, ``mean_absolute_percentage_error``,
    ``median_absolute_error``, ``r2_score``, ``explained_variance_score`` and
    ``max_error``, and yardstick ``smape``.

    Parameters
    ----------
    y_true : pl.Expr or str
        Observed values.
    y_pred : pl.Expr or str
        Predicted values.

    Returns
    -------
    pl.Expr
        Expression returning struct{n: u32, mae, mse, rmse, mape, smape, median_ae, r2,
        explained_variance, max_error} (all f64). ``mape`` and ``smape`` are fractions,
        not percentages. ``r2`` and ``explained_variance`` follow scikit-learn for a
        constant ``y_true`` (1 for a perfect fit, else 0) and are NaN for one row. Rows
        with a null or NaN value are dropped; no rows give NaN and ``n = 0``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [3.0, -0.5, 2.0, 7.0], "f": [2.5, 0.0, 2.0, 8.0]})
    >>> df.select(ps.regression_metrics("y", "f").alias("m")).unnest("m")
    """
    return _plugin("pl_regression_metrics", [_num(y_true), _num(y_pred)])


def ndcg_at_k(relevance: pl.Expr | str, score: pl.Expr | str, k: int = 10) -> pl.Expr:
    """
    Normalised discounted cumulative gain at ``k`` of one ranking.

    Matches scikit-learn ``ndcg_score([relevance], [score], k=k)`` (linear gain,
    ``log2`` discount, tied scores averaged). Use ``group_by(query).agg(...)`` for one
    value per query, or :func:`ranking_metrics` for averages over queries.

    Parameters
    ----------
    relevance : pl.Expr or str
        Non-negative graded relevance of each item.
    score : pl.Expr or str
        Ranking scores; larger ranks first.
    k : int, default 10
        Cut-off.

    Returns
    -------
    pl.Expr
        Float64 expression (0 when no item is relevant; NaN without rows).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"rel": [10, 0, 0, 1, 5], "s": [0.1, 0.2, 0.3, 4.0, 70.0]})
    >>> df.select(ps.ndcg_at_k("rel", "s", k=5))  # 0.6957
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    return _plugin(
        "pl_ndcg_at_k", [_num(relevance), _num(score), pl.lit(k, dtype=pl.UInt32)]
    )


def ranking_metrics(
    query: pl.Expr | str,
    relevance: pl.Expr | str,
    score: pl.Expr | str,
    k: int = 10,
    min_relevance: float | None = None,
    include_no_feedback: bool = False,
) -> pl.Expr:
    """
    Ranking metric suite averaged over queries (NDCG, MAP, MRR, precision, recall,
    hit rate at ``k``).

    Long format: one row per (query, item). Per query, the items are ranked by
    decreasing ``score``; NDCG@k follows scikit-learn, the other metrics evidently's
    ``RecSys`` preset (AP@k normalised by ``min(k, relevant items)``).

    Parameters
    ----------
    query : pl.Expr or str
        Query (user / session) identifier; cast to String.
    relevance : pl.Expr or str
        Non-negative graded relevance of each item.
    score : pl.Expr or str
        Ranking scores; larger ranks first.
    k : int, default 10
        Cut-off.
    min_relevance : float, optional
        An item counts as relevant for MAP, MRR, precision, recall and hit rate when
        its relevance is ``>= min_relevance``; by default when it is ``> 0``. NDCG
        always uses the graded relevance.
    include_no_feedback : bool, default False
        Keep queries without any relevant item in the averages (they score 0);
        evidently's ``no_feedback_users``.

    Returns
    -------
    pl.Expr
        Expression returning struct{n_queries: u32, ndcg, map, mrr, precision, recall,
        hit_rate} (f64). Rows with a null value are dropped; no rows, or (without
        ``include_no_feedback``) no relevant item in any query, give NaN and
        ``n_queries = 0``.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame(
    ...     {
    ...         "q": [1, 1, 1, 2, 2, 2],
    ...         "rel": [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    ...         "s": [0.9, 0.8, 0.1, 0.7, 0.5, 0.2],
    ...     }
    ... )
    >>> df.select(ps.ranking_metrics("q", "rel", "s", k=2).alias("m")).unnest("m")
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    return _plugin(
        "pl_ranking_metrics",
        [
            _col(query).cast(pl.String),
            _num(relevance),
            _num(score),
            pl.lit(k, dtype=pl.UInt32),
            pl.lit(min_relevance, dtype=pl.Float64),
            pl.lit(include_no_feedback, dtype=pl.Boolean),
        ],
    )


# =============================================================================
# Accuracy indexes (anofox-regression, Hmisc / rms)
# =============================================================================


def concordance(
    y: pl.Expr | str,
    pred: pl.Expr | str,
    weights: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    Concordance of a prediction with an ordered response: C, Somers' Dxy,
    Goodman-Kruskal gamma and Kendall tau-a.

    Counts the pairs with different ``y`` as concordant (larger ``pred`` with larger
    ``y``), discordant or tied in ``pred``, weighting a pair by ``w_i w_j``
    (``survival::concordancefit``; the rank statistics of ``rms::lrm`` / ``orm``).
    For a binary ``y``, ``c`` is the ROC area (see :func:`auc`).

    Parameters
    ----------
    y : pl.Expr or str
        Ordered response (binary, ordinal or continuous).
    pred : pl.Expr or str
        Prediction (linear predictor, probability, expected value).
    weights : pl.Expr or str, optional
        Non-negative case weights.

    Returns
    -------
    pl.Expr
        Expression returning struct{c, dxy, gamma, tau_a, concordant, discordant,
        tied_x, tied_y, tied_xy (f64), n: u32}. ``c = (concordant + tied_x / 2) /
        (concordant + discordant + tied_x)``, ``dxy = 2 (c - 1/2)``; ``tied_x`` are
        pairs tied in ``pred`` only, ``tied_y`` in ``y`` only, ``tied_xy`` in both.
        Rows with a null or non-finite value are dropped; no comparable pair gives NaN
        indexes.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame({"y": [1, 2, 2, 3, 3], "lp": [0.1, 0.5, 0.3, 0.9, 0.4]})
    >>> df.select(ps.concordance("y", "lp").alias("c")).unnest("c")
    """
    return _plugin("pl_concordance", [_num(y), _num(pred), _weights(weights)])


def rcorr_cens(
    time: pl.Expr | str,
    event: pl.Expr | str,
    pred: pl.Expr | str,
) -> pl.Expr:
    """
    Harrell's C for right-censored survival data (``Hmisc::rcorr.cens``).

    A pair is usable when the shorter time is an event (or the times are equal and only
    one is an event); it is concordant when the earlier failure has the smaller
    ``pred``, ties in ``pred`` count one half.

    Parameters
    ----------
    time : pl.Expr or str
        Follow-up times.
    event : pl.Expr or str
        Event indicator: boolean or 1 (event) / 0 (censored).
    pred : pl.Expr or str
        Prediction where larger means longer survival (pass ``-lp`` for a Cox linear
        predictor).

    Returns
    -------
    pl.Expr
        Expression returning struct{c: f64, dxy: f64, sd: f64, n: u32, missing: u32,
        uncensored: u32, relevant_pairs: f64, concordant: f64, uncertain: f64}, the
        ``rcorr.cens`` vector (``sd`` is the standard deviation of ``dxy``; pair counts
        are over ordered pairs). Null rows are dropped; non-finite ones are counted in
        ``missing``.

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, if an event value is not 0 / 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> df = pl.DataFrame(
    ...     {"t": [5, 8, 3, 9, 12, 4], "e": [1, 0, 1, 1, 0, 1], "x": [2.0, 3.0, 1.0, 2.5, 4.0, 1.5]}
    ... )
    >>> df.select(ps.rcorr_cens("t", "e", "x").alias("r")).unnest("r")
    """
    return _plugin("pl_rcorr_cens", [_num(time), _num(event), _num(pred)])


def lrm_stats(
    y: pl.Expr | str,
    lp: pl.Expr | str,
    df: float,
    weights: pl.Expr | str | None = None,
) -> pl.Expr:
    """
    The ``stats`` vector of a binary ``rms::lrm`` fit, from its linear predictor.

    Computes the model likelihood-ratio chi-square (null minus model deviance, both from
    ``y`` and ``lp``), the rank indexes, explained-variation measures, Brier score and
    g-indexes that ``print(lrm_fit)`` reports. ``lp`` must be the linear predictor with
    intercept at the maximum likelihood estimate (e.g. ``ps.logistic`` / ``Logistic``
    fitted values on the logit scale).

    Parameters
    ----------
    y : pl.Expr or str
        Binary response, 0 / 1 (or boolean).
    lp : pl.Expr or str
        Linear predictor ``X beta``.
    df : float
        Model degrees of freedom (number of non-intercept coefficients).
    weights : pl.Expr or str, optional
        Non-negative case weights.

    Returns
    -------
    pl.Expr
        Expression returning struct{obs: u32, sum_weights, model_lr, df, p_value, c,
        dxy, gamma, tau_a, r2, r2_n, r2_adj, r2_ess, r2_adj_ess, effective_sample_size,
        brier, g, gr, gp} (f64). ``r2`` is Nagelkerke's R²; ``r2_n``, ``r2_adj``,
        ``r2_ess`` and ``r2_adj_ess`` are ``Hmisc::R2Measures``' ``R2(n)``,
        ``R2(p,n)``, ``R2(m)`` and ``R2(p,m)`` with ``m`` the effective sample size
        ``3 n1 n0 / n``. ``g`` is the g-index (Gini's mean difference of ``lp``), ``gr``
        ``exp(g)`` and ``gp`` the g-index on the probability scale.

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, for a response other than 0 / 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> d = pl.DataFrame({"y": [0, 0, 1, 1, 0, 1, 1, 0], "lp": [-1.2, -0.3, 0.4, 1.5, 0.2, 0.9, -0.1, -0.8]})
    >>> d.select(ps.lrm_stats("y", "lp", df=1).alias("s")).unnest("s")
    """
    return _plugin(
        "pl_lrm_stats",
        [_num(y), _num(lp), _weights(weights), pl.lit(float(df), dtype=pl.Float64)],
    )


def val_prob(y: pl.Expr | str, prob: pl.Expr | str) -> pl.Expr:
    """
    External validation of predicted probabilities (``rms::val.prob(p, y, pl=FALSE)``).

    Parameters
    ----------
    y : pl.Expr or str
        Binary outcome, 0 / 1 (or boolean).
    prob : pl.Expr or str
        Predicted probabilities from a model fitted elsewhere.

    Returns
    -------
    pl.Expr
        Expression returning struct{dxy, c, r2, d, d_chisq, d_p, u, u_chisq, u_p, q,
        brier, intercept, slope, emax, e90, eavg, s_z, s_p (f64), n: u32}: Somers'
        ``dxy``, the ROC area ``c``, Nagelkerke ``r2``, the discrimination index ``d``
        (with its chi-square and p-value), the unreliability index ``u`` (chi-square
        and p-value for "intercept 0, slope 1"), the quality index ``q = d - u``,
        ``brier``, the logistic calibration ``intercept`` and ``slope``, the maximum /
        90th percentile / mean absolute calibration error of the lowess calibration
        curve (``emax``, ``e90``, ``eavg``) and Spiegelhalter's z test (``s_z``,
        ``s_p``). Probabilities of exactly 0 or 1 are left out of the logistic
        calibration (as R). Fewer than 2 rows give NaN.

    Raises
    ------
    polars.exceptions.ComputeError
        At evaluation, for an outcome other than 0 / 1.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> d = pl.DataFrame({"y": [0, 0, 1, 1, 0, 1, 1, 0], "p": [0.2, 0.4, 0.6, 0.8, 0.5, 0.7, 0.45, 0.3]})
    >>> d.select(ps.val_prob("y", "p").alias("v")).unnest("v")
    """
    return _plugin("pl_val_prob", [_num(y), _num(prob)])


def gini_md(x: pl.Expr | str) -> pl.Expr:
    """
    Gini's mean difference ``sum_{i != j} |x_i - x_j| / (n (n - 1))`` (``Hmisc::GiniMd``).

    Applied to a linear predictor it is the g-index of Harrell's RMS, a robust measure
    of the spread of predictions.

    Parameters
    ----------
    x : pl.Expr or str
        Values; null and non-finite values are dropped.

    Returns
    -------
    pl.Expr
        Float64 expression (NaN for fewer than 2 values).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.DataFrame({"x": [1.0, 2.0, 4.0, 7.0]}).select(ps.gini_md("x"))
    """
    return _plugin("pl_gini_md", [_num(x)])


def effective_sample_size(freq: pl.Expr | str) -> pl.Expr:
    """
    Effective sample size ``n (1 - sum P_k^3)`` of an ordinal or binary response.

    Harrell (RMS 2nd ed. §4.5): ``P_k = freq_k / n`` and ``n = sum freq``;
    ``3 n1 n0 / n`` for a binary response. Feed it the category counts, e.g.
    ``df.group_by("y").len()`` then ``select(ps.effective_sample_size("len"))``.

    Parameters
    ----------
    freq : pl.Expr or str
        Frequency of each response category (one row per category).

    Returns
    -------
    pl.Expr
        Float64 expression (NaN without a positive total or for a negative frequency).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.DataFrame({"n": [60, 140]}).select(ps.effective_sample_size("n"))  # 126
    """
    return _plugin("pl_effective_sample_size", [_num(freq)])


def nagelkerke_r2(
    lr: pl.Expr | str | float,
    null_deviance: pl.Expr | str | float,
    n: pl.Expr | str | float,
) -> pl.Expr:
    """
    Nagelkerke R² ``(1 - exp(-LR/n)) / (1 - exp(-D0/n))`` (elementwise, as ``rms::lrm``).

    Parameters
    ----------
    lr : pl.Expr, str or float
        Model likelihood-ratio chi-square.
    null_deviance : pl.Expr, str or float
        Null deviance ``D0 = -2 log L0``.
    n : pl.Expr, str or float
        Number of observations (sum of weights).

    Returns
    -------
    pl.Expr
        Float64 expression.

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.select(ps.nagelkerke_r2(25.3, 240.0, 200))
    """
    return _plugin(
        "pl_nagelkerke_r2", [_num(lr), _num(null_deviance), _num(n)], elementwise=True
    )


def r2_measures(
    lr: pl.Expr | str | float,
    p: pl.Expr | str | float,
    n: pl.Expr | str | float,
    ess: pl.Expr | str | float | None = None,
) -> pl.Expr:
    """
    Explained-variation measures of ``Hmisc::R2Measures`` (RMS 2nd ed. §4.5), elementwise.

    Parameters
    ----------
    lr : pl.Expr, str or float
        Model likelihood-ratio chi-square.
    p : pl.Expr, str or float
        Its degrees of freedom.
    n : pl.Expr, str or float
        Number of observations.
    ess : pl.Expr, str or float, optional
        Effective sample size ``m`` (see :func:`effective_sample_size`).

    Returns
    -------
    pl.Expr
        Expression returning struct{r2, r2_adj, r2_ess, r2_adj_ess} (f64): Maddala /
        Cox-Snell ``R2(n) = 1 - exp(-LR/n)``, ``R2(p,n) = 1 - exp(-max(LR - p, 0)/n)``
        and the same two with ``m`` in place of ``n`` (null without ``ess``; NaN when
        ``ess == n``, as R).

    Examples
    --------
    >>> import polars as pl
    >>> import polars_statistics as ps
    >>>
    >>> pl.select(ps.r2_measures(25.3, 4, 200, ess=60).alias("r2")).unnest("r2")
    """
    ess_e = pl.lit(None, dtype=pl.Float64) if ess is None else _num(ess)
    return _plugin(
        "pl_r2_measures", [_num(lr), _num(p), _num(n), ess_e], elementwise=True
    )
