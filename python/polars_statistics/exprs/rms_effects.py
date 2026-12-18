"""rms-style effects of a fitted model: inter-quartile-range effects
(``rms_summary``, as ``summary.rms``), contrasts (``rms_contrast``, as
``contrast.rms``) and partial-effect curves (``rms_predict``, as ``Predict``),
backed by ``anofox_regression::effects``.

Each expression fits an OLS or logistic model per group, with the formula's
terms. The predictors are the formula's main effects: plain variables
(linear), ``rcs()``, ``lsp()`` and ``cat()`` terms, plus two-way interactions
of them (including rms ``%ia%``). Spline knots are frozen in the formula or
placed on each group's data (``rcspline.eval``), and the ``datadist`` limits
(quartiles for effects, median or mode to adjust to, the ``10/n`` quantiles
for curves) come from the group's data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl
from polars.plugins import register_plugin_function

from polars_statistics.formula.model_terms import TermInfo, Terms

LIB = Path(__file__).parent.parent

_KINDS = ("linear", "rcs", "lsp", "categorical")


class _Spec:
    """The predictors of a formula, as kwargs and input expressions."""

    def __init__(self, formula: str | Terms, model: str, level: float, what: str):
        t = Terms.from_formula(formula) if isinstance(formula, str) else formula
        if not isinstance(t, Terms):
            raise TypeError(f"{what}: expected a formula string or ps.Terms, got {type(formula)!r}")
        if t.response is None:
            raise ValueError(f"{what}: the formula needs a response, e.g. 'y ~ rcs(x, 4) + z'")
        m = str(model).lower()
        if m not in ("ols", "logistic"):
            raise ValueError(f"{what}: model must be 'ols' or 'logistic', got {model!r}")
        if not (0.0 < level < 1.0):
            raise ValueError(f"{what}: level must be in (0, 1), got {level}")
        t.rms_kwargs()  # validates the interactions
        self.what = what
        self.response = t.response
        self.mains: list[TermInfo] = [ti for ti in t.terms if ti.kind != "interaction"]
        for ti in self.mains:
            if ti.kind not in _KINDS:
                raise ValueError(
                    f"{what}: term {ti.name!r} ({ti.kind}) is not supported; effects take "
                    "plain variables, rcs(), lsp() and cat() terms"
                )
        index = {ti.name: k for k, ti in enumerate(self.mains)}
        self.interactions: list[list[int]] = []
        self.restricted: list[bool] = []
        for ti in t.terms:
            if ti.kind == "interaction":
                self.interactions.append([index[n] for n in ti.interaction_of])
                self.restricted.append(ti.restricted)
        self.kwargs: dict[str, Any] = {
            "predictor_names": [ti.name for ti in self.mains],
            "predictor_kinds": [ti.kind for ti in self.mains],
            "predictor_knots": [self._knots(ti) for ti in self.mains],
            "predictor_n_knots": [
                int(ti.options.get("n_knots", 5)) if ti.kind == "rcs" else None for ti in self.mains
            ],
            "predictor_norm": [
                int(ti.options.get("norm", 2)) if ti.kind == "rcs" else None for ti in self.mains
            ],
            "predictor_fractied": [
                float(ti.options.get("fractied", 0.05)) if ti.kind == "rcs" else None
                for ti in self.mains
            ],
            "predictor_n_levels": [
                len(ti.options["levels"]) if ti.kind == "categorical" else None for ti in self.mains
            ],
            "predictor_level_labels": [
                [_label(v) for v in ti.options["levels"]] if ti.kind == "categorical" else None
                for ti in self.mains
            ],
            "interactions": self.interactions,
            "interaction_restricted": self.restricted,
            "model": m,
            "level": float(level),
        }

    @staticmethod
    def _knots(ti: TermInfo) -> list[float] | None:
        knots = ti.options.get("knots")
        return None if knots is None else [float(k) for k in knots]

    def inputs(self) -> list[pl.Expr]:
        exprs = [pl.col(self.response).cast(pl.Float64)]
        for ti in self.mains:
            var = ti.variables[0]
            if ti.kind == "categorical":
                levels = ti.options["levels"]
                numeric = not isinstance(levels[0], str)
                col = pl.col(var).cast(pl.Float64 if numeric else pl.String)
                exprs.append(
                    col.replace_strict(
                        levels, list(range(len(levels))), default=None, return_dtype=pl.Float64
                    )
                )
            else:
                exprs.append(pl.col(var).cast(pl.Float64))
        return exprs

    def position(self, name: str) -> int:
        for k, ti in enumerate(self.mains):
            if ti.name == name:
                return k
        raise ValueError(
            f"{self.what}: {name!r} is not a predictor (predictors: "
            f"{[ti.name for ti in self.mains]})"
        )

    def code(self, k: int, value: Any) -> float:
        ti = self.mains[k]
        if ti.kind != "categorical":
            v = float(value)
            if v != v or v in (float("inf"), float("-inf")):
                raise ValueError(f"{self.what}: {ti.name} must be finite, got {value!r}")
            return v
        levels = ti.options["levels"]
        for j, lev in enumerate(levels):
            if lev == value or (not isinstance(lev, str) and _same_number(lev, value)):
                return float(j)
        raise ValueError(f"{self.what}: {value!r} is not a level of {ti.name} ({levels})")

    def setting(self, s: Mapping[str, Any] | None, arg: str) -> list[tuple[int, float]]:
        if not isinstance(s, Mapping):
            raise TypeError(f"{self.what}: {arg} must be a dict of predictor values")
        out = []
        for name, value in s.items():
            k = self.position(name)
            out.append((k, self.code(k, value)))
        return out


def _label(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _same_number(level: Any, value: Any) -> bool:
    try:
        return float(level) == float(value)
    except (TypeError, ValueError):
        return False


def _plugin(name: str, spec: _Spec, kwargs: dict[str, Any]) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        function_name=name,
        args=spec.inputs(),
        kwargs={**spec.kwargs, **kwargs},
        returns_scalar=True,
    )


def rms_summary(
    formula: str | Terms,
    *,
    model: Literal["ols", "logistic"] = "ols",
    level: float = 0.95,
) -> pl.Expr:
    """Inter-quartile-range effects, as ``summary.rms``.

    Fits ``model`` with the formula's terms and reports, for every numeric
    predictor, the change in the linear predictor from its lower to its upper
    quartile (``datadist`` limits), and for every non-reference level of a
    categorical predictor its effect against the adjust-to level (the most
    frequent). The other predictors are held at their adjust-to values
    (median or mode), so an interaction's effect depends on them, as in rms.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response. Main effects may be plain variables,
        ``rcs()``, ``lsp()`` or ``cat()`` terms; interactions are two-way.
    model : {"ols", "logistic"}, default "ols"
        ``"ols"`` (t-based intervals, ``rms::ols``) or ``"logistic"``
        (normal-based, ``rms::lrm``; adds odds ratios).
    level : float, default 0.95
        Confidence level.

    Returns
    -------
    pl.Expr
        Struct with parallel lists, one entry per effect: ``predictor``,
        ``low`` / ``high`` / ``diff`` (numeric predictors), ``low_level`` /
        ``high_level`` (categorical), ``effect``, ``se``, ``lower``, ``upper``,
        and for a logistic model ``ratio``, ``ratio_lower``, ``ratio_upper``
        (odds ratios; null for OLS); plus ``n_observations``.

    Examples
    --------
    >>> f = "y ~ rcs(age, 4) * sex + cat(grade, c(1, 2, 3))"
    >>> df.select(ps.rms_summary(f, model="logistic").alias("s"))
    """
    spec = _Spec(formula, model, level, "rms_summary")
    return _plugin("pl_rms_summary", spec, {})


def rms_contrast(
    formula: str | Terms,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    a2: Mapping[str, Any] | None = None,
    b2: Mapping[str, Any] | None = None,
    model: Literal["ols", "logistic"] = "ols",
    level: float = 0.95,
) -> pl.Expr:
    """Contrast of two settings of the predictors, as ``contrast.rms``.

    The difference of the linear predictor between setting ``a`` and setting
    ``b`` (a log odds ratio for a logistic model). Predictors not named in a
    setting are held at their adjust-to values. With ``a2`` and ``b2``, the
    double difference ``(a - b) - (a2 - b2)``, e.g. how an effect changes
    across an interacting predictor.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response (see :func:`rms_summary`).
    a, b : dict
        Settings, ``{predictor: value}``; categorical values are levels.
    a2, b2 : dict, optional
        Second pair for a double contrast (both or neither).
    model : {"ols", "logistic"}, default "ols"
    level : float, default 0.95

    Returns
    -------
    pl.Expr
        Struct ``estimate``, ``se``, ``lower``, ``upper``, ``statistic``
        (t or z), ``p_value``, ``n_observations``.

    Examples
    --------
    >>> df.select(ps.rms_contrast("y ~ rcs(age, 4) * sex", {"age": 60}, {"age": 45}))
    """
    spec = _Spec(formula, model, level, "rms_contrast")
    if (a2 is None) != (b2 is None):
        raise ValueError("rms_contrast: a double contrast needs both a2 and b2")
    kwargs: dict[str, Any] = {"a": spec.setting(a, "a"), "b": spec.setting(b, "b")}
    if a2 is not None:
        kwargs["a2"] = spec.setting(a2, "a2")
        kwargs["b2"] = spec.setting(b2, "b2")
    return _plugin("pl_rms_contrast", spec, kwargs)


def rms_predict(
    formula: str | Terms,
    predictor: str,
    *,
    values: Sequence[Any] | None = None,
    model: Literal["ols", "logistic"] = "ols",
    level: float = 0.95,
    simultaneous: bool = False,
) -> pl.Expr:
    """Partial-effect curve of one predictor, as ``rms::Predict``.

    The linear predictor (with its standard error and confidence band) as
    ``predictor`` varies, the other predictors held at their adjust-to
    values. For a logistic model the curve is on the log-odds scale.

    Parameters
    ----------
    formula : str or Terms
        Formula with a response (see :func:`rms_summary`).
    predictor : str
        The predictor to vary.
    values : sequence, optional
        Values to evaluate (levels for a categorical predictor). Default: 200
        points between the ``10/n`` quantiles (``datadist``), or every level.
    model : {"ols", "logistic"}, default "ols"
    level : float, default 0.95
    simultaneous : bool, default False
        Simultaneous band over the evaluated values (``conf.type =
        "simultaneous"``) instead of pointwise intervals.

    Returns
    -------
    pl.Expr
        Struct with parallel lists ``value``, ``level`` (categorical level,
        null otherwise), ``estimate``, ``se``, ``lower``, ``upper``; scalars
        ``critical`` (the band's critical value) and ``n_observations``.

    Examples
    --------
    >>> p = df.select(ps.rms_predict("y ~ rcs(age, 4) + sex", "age").alias("p"))
    >>> p.select(pl.col("p").struct.field("value", "estimate", "lower", "upper")).explode(pl.all())
    """
    spec = _Spec(formula, model, level, "rms_predict")
    k = spec.position(predictor)
    kwargs: dict[str, Any] = {"predictor": k, "simultaneous": bool(simultaneous)}
    if values is not None:
        vals = [spec.code(k, v) for v in values]
        if not vals:
            raise ValueError("rms_predict: values must not be empty")
        kwargs["values"] = vals
    return _plugin("pl_rms_predict", spec, kwargs)
