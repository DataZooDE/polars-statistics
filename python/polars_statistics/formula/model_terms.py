"""The term structure of a model formula (``ps.Terms``).

A design matrix built from a formula has more columns than terms: ``rcs(age, 4)``
is one term with three columns, two of them nonlinear. rms-style inference works
on terms, not columns (a Wald chunk test of ``age`` tests all three columns, its
``Nonlinear`` row the last two). :class:`Terms` records that mapping once, from
the formula, so the design expressions and the term metadata cannot drift apart.

See ``.planning/research/TERMS-DESIGN.md`` for how later consumers (Wald
``anova``, ``fastbw``, effects / contrasts, nomograms, ``pentrace``) use it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import polars as pl

from polars_statistics.formula.expander import (
    _expand_single_term,
    term_nonlinear,
)
from polars_statistics.formula.parser import FormulaParser
from polars_statistics.formula.terms import (
    CategoricalTerm,
    InteractionTerm,
    PolyTerm,
    ProductTerm,
    SimpleTerm,
    SplineTerm,
    Term,
    TransformTerm,
)


@dataclass(frozen=True)
class TermInfo:
    """One model term and the design columns it owns.

    Attributes
    ----------
    name : str
        Term label (``"age"`` for ``rcs(age, 4)``, ``"x1:x2"`` for an
        interaction, ``"I(x^2)"`` for a transform).
    kind : str
        ``"linear"``, ``"rcs"``, ``"lsp"``, ``"bs"``, ``"poly"``,
        ``"transform"``, ``"categorical"`` or ``"interaction"``.
    variables : tuple of str
        Data columns the term is built from.
    columns : tuple of int
        0-based positions of its columns in the design (intercept excluded).
    column_names : tuple of str
        Names of those columns.
    nonlinear : tuple of bool
        Per column: part of the term's nonlinear component (the ``Nonlinear``
        sub-test of rms ``anova``).
    options : dict
        Basis options of a spline term (``knots``, ``n_knots``, ...), or the
        ``levels`` of a categorical term (the first is the reference).
    interaction_of : tuple of str
        For an interaction: the names of the two (or more) terms it multiplies;
        empty otherwise.
    restricted : bool
        For an interaction of two splines: the rms ``%ia%`` form without the
        doubly nonlinear columns.
    """

    name: str
    kind: str
    variables: tuple[str, ...]
    columns: tuple[int, ...]
    column_names: tuple[str, ...]
    nonlinear: tuple[bool, ...]
    options: dict = field(default_factory=dict, compare=False)
    interaction_of: tuple[str, ...] = ()
    restricted: bool = False

    @property
    def nonlinear_columns(self) -> tuple[int, ...]:
        """Design positions of the nonlinear columns."""
        return tuple(c for c, nl in zip(self.columns, self.nonlinear) if nl)

    @property
    def is_nonlinear(self) -> bool:
        """Whether the term has a nonlinear component."""
        return any(self.nonlinear)

    def to_dict(self) -> dict:
        """Plain-data form (the wire format later Rust consumers rebuild a
        ``TermMap`` from)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "variables": list(self.variables),
            "columns": list(self.columns),
            "column_names": list(self.column_names),
            "nonlinear": list(self.nonlinear),
            "interaction_of": list(self.interaction_of) if self.kind == "interaction" else None,
        }


def _describe(term: Term) -> tuple[str, str, tuple[str, ...]]:
    if isinstance(term, SimpleTerm):
        return term.name, "linear", (term.name,)
    if isinstance(term, InteractionTerm):
        return ":".join(term.variables), "interaction", tuple(term.variables)
    if isinstance(term, PolyTerm):
        return term.variable, "poly", (term.variable,)
    if isinstance(term, TransformTerm):
        return f"I({term.variable}^{term.power})", "transform", (term.variable,)
    if isinstance(term, SplineTerm):
        return term.variable, term.kind, (term.variable,)
    if isinstance(term, CategoricalTerm):
        return term.variable, "categorical", (term.variable,)
    if isinstance(term, ProductTerm):
        left, _, lv = _describe(term.left)
        right, _, rv = _describe(term.right)
        op = " %ia% " if term.restricted else ":"
        variables = tuple(dict.fromkeys(lv + rv))
        return f"{left}{op}{right}", "interaction", variables
    raise TypeError(f"Unknown term type: {type(term)}")


def _parents(term: Term) -> tuple[str, ...]:
    if isinstance(term, InteractionTerm):
        return tuple(term.variables)
    if isinstance(term, ProductTerm):
        return (_describe(term.left)[0], _describe(term.right)[0])
    return ()


def _options(term: Term) -> dict:
    if isinstance(term, SplineTerm):
        return dict(term.options)
    if isinstance(term, CategoricalTerm):
        return {"levels": list(term.levels)}
    return {}



class Terms:
    """Term structure of a model formula: which design columns belong to which
    term, and which of them are nonlinear.

    Build it with :meth:`Terms.from_formula` (or ``ps.terms(formula)``). The
    design columns are :attr:`exprs` (the same expressions every
    ``*_formula`` builder fits), in the order of :attr:`column_names`; column
    positions are 0-based and exclude the intercept.

    Examples
    --------
    >>> t = ps.Terms.from_formula("y ~ rcs(age, 4) + sex + lsp(dose, c(1, 2))")
    >>> t.names
    ['age', 'sex', 'dose']
    >>> t["age"].columns, t["age"].nonlinear_columns
    ((0, 1, 2), (1, 2))
    >>> # per-term sums of squares of the spline model with today's anova_table
    >>> df.select(ps.anova_table(t.response, *t.exprs, **t.anova_kwargs()))
    """

    def __init__(self, response: str | None, terms: list[TermInfo], exprs: list[pl.Expr]):
        self._response = response
        self._terms = tuple(terms)
        self._exprs = list(exprs)
        seen: set[str] = set()
        for t in self._terms:
            if t.name in seen:
                raise ValueError(f"duplicate term {t.name!r} in the formula")
            seen.add(t.name)

    @classmethod
    def from_formula(cls, formula: str) -> Terms:
        """Parse an R-style formula (``"y ~ rcs(age, 4) + sex"``; the response
        may be omitted: ``"~ rcs(age, 4) + sex"``)."""
        text = formula.strip()
        response: str | None = None
        if text.startswith("~"):
            parsed = FormulaParser().parse("_response_ " + text)
        else:
            parsed = FormulaParser().parse(text)
            response = parsed.response
        infos: list[TermInfo] = []
        exprs: list[pl.Expr] = []
        pos = 0
        for term in parsed.terms:
            term_exprs, names = _expand_single_term(term)
            name, kind, variables = _describe(term)
            n = len(names)
            infos.append(
                TermInfo(
                    name=name,
                    kind=kind,
                    variables=variables,
                    columns=tuple(range(pos, pos + n)),
                    column_names=tuple(names),
                    nonlinear=tuple(term_nonlinear(term, n)),
                    options=_options(term),
                    interaction_of=_parents(term),
                    restricted=isinstance(term, ProductTerm) and term.restricted,
                )
            )
            exprs.extend(term_exprs)
            pos += n
        return cls(response, infos, exprs)

    @property
    def response(self) -> str | None:
        """The response column (None for a one-sided formula)."""
        return self._response

    @property
    def terms(self) -> tuple[TermInfo, ...]:
        """The terms, in formula order."""
        return self._terms

    @property
    def names(self) -> list[str]:
        """Term names, in formula order."""
        return [t.name for t in self._terms]

    @property
    def column_names(self) -> list[str]:
        """Design column names, in design order."""
        return [c for t in self._terms for c in t.column_names]

    @property
    def n_columns(self) -> int:
        """Number of design columns (intercept excluded)."""
        return sum(len(t.columns) for t in self._terms)

    @property
    def exprs(self) -> list[pl.Expr]:
        """One expression per design column, aliased to :attr:`column_names`."""
        return [e.alias(n) for e, n in zip(self._exprs, self.column_names)]

    @property
    def nonlinear(self) -> list[bool]:
        """Per design column: nonlinear flag."""
        return [nl for t in self._terms for nl in t.nonlinear]

    def __len__(self) -> int:
        return len(self._terms)

    def __iter__(self) -> Iterator[TermInfo]:
        return iter(self._terms)

    def __getitem__(self, name: str) -> TermInfo:
        for t in self._terms:
            if t.name == name:
                return t
        raise KeyError(f"no term {name!r} (terms: {self.names})")

    def __contains__(self, name: object) -> bool:
        return any(t.name == name for t in self._terms)

    def columns(self, name: str) -> tuple[int, ...]:
        """Design positions of a term's columns."""
        return self[name].columns

    def nonlinear_columns(self, name: str) -> tuple[int, ...]:
        """Design positions of a term's nonlinear columns."""
        return self[name].nonlinear_columns

    def anova_kwargs(self) -> dict:
        """``terms=`` / ``term_names=`` for :func:`polars_statistics.anova_table`
        (one row per term instead of per column)."""
        return {"terms": [list(t.columns) for t in self._terms], "term_names": self.names}

    def rms_kwargs(self) -> dict:
        """The term structure as plain kwargs for the rms consumers
        (:func:`polars_statistics.wald_anova`, :func:`polars_statistics.fastbw`).

        Interactions refer to their parent terms by position; each must be a
        two-way interaction of main-effect terms that are in the model (as for
        rms ``anova``).

        Raises
        ------
        ValueError
            An interaction whose parent is missing, is itself an interaction,
            or (for a plain ``a:b`` product) has more than one column.
        """
        index = {t.name: k for k, t in enumerate(self._terms)}
        interaction: list[list[int] | None] = []
        for t in self._terms:
            if t.kind != "interaction":
                interaction.append(None)
                continue
            if len(t.interaction_of) != 2:
                raise ValueError(f"term {t.name!r}: rms anova handles two-way interactions only")
            parents = []
            for name in t.interaction_of:
                k = index.get(name)
                if k is None:
                    raise ValueError(
                        f"term {t.name!r}: its main effect {name!r} is not in the model "
                        "(rms anova tests an interaction together with its main effects)"
                    )
                parent = self._terms[k]
                if parent.kind == "interaction":
                    raise ValueError(f"term {t.name!r}: parent {name!r} is an interaction")
                parents.append(k)
            a, b = (self._terms[k] for k in parents)
            expected = len(a.columns) * len(b.columns)
            if not t.restricted and len(t.columns) != expected:
                raise ValueError(
                    f"term {t.name!r} multiplies the raw columns, but its main effects have "
                    f"{len(a.columns)} and {len(b.columns)} columns; write the interaction "
                    "with the same terms, e.g. rcs(x, 4):z or cat(g, c(...)):z"
                )
            interaction.append(parents)
        return {
            "term_names": self.names,
            "term_columns": [list(t.columns) for t in self._terms],
            "term_nonlinear": [list(t.nonlinear) for t in self._terms],
            "term_interaction": interaction,
            "term_restricted": [t.restricted for t in self._terms],
        }

    def design(self, df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
        """The design columns of ``df`` (spline knots placed on ``df``)."""
        return df.select(self.exprs)

    def to_dicts(self) -> list[dict]:
        """Plain-data form of every term (see :meth:`TermInfo.to_dict`)."""
        return [t.to_dict() for t in self._terms]

    def __repr__(self) -> str:
        lhs = self._response or ""
        parts = []
        for t in self._terms:
            nl = len(t.nonlinear_columns)
            extra = f", {nl} nonlinear" if nl else ""
            parts.append(f"{t.name} [{t.kind}: {len(t.columns)} col{extra}]")
        return f"Terms({lhs} ~ " + " + ".join(parts) + ")"


def terms(formula: str) -> Terms:
    """Term structure of a formula; shorthand for :meth:`Terms.from_formula`.

    Examples
    --------
    >>> ps.terms("y ~ rcs(age, 4) + sex").anova_kwargs()
    {'terms': [[0, 1, 2], [3]], 'term_names': ['age', 'sex']}
    """
    return Terms.from_formula(formula)
