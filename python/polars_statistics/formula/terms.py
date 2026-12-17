"""Term dataclasses for formula parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


@dataclass
class SimpleTerm:
    """A simple variable term like 'x1'."""

    name: str


@dataclass
class InteractionTerm:
    """An interaction term like 'x1:x2' (product of variables)."""

    variables: list[str]


@dataclass
class PolyTerm:
    """A polynomial term like 'poly(x, 2)'."""

    variable: str
    degree: int
    raw: bool = False  # If True, use raw polynomials (x, x^2); if False, center them


@dataclass
class TransformTerm:
    """An explicit transform like 'I(x^2)'."""

    variable: str
    power: int


@dataclass
class SplineTerm:
    """A regression-spline term: ``rcs(x, 4)``, ``lsp(x, c(1, 2))`` or ``bs(x, 5)``.

    ``kind`` is ``"rcs"``, ``"lsp"`` or ``"bs"``; ``options`` holds the keyword
    arguments of the matching basis expression (:func:`polars_statistics.rcs`,
    :func:`polars_statistics.lsp`, :func:`polars_statistics.bspline`).
    """

    kind: str
    variable: str
    options: dict = field(default_factory=dict)


@dataclass
class CategoricalTerm:
    """A categorical term ``cat(g, c(1, 2, 3))`` / ``cat(g, c("a", "b"))``.

    Expands to one treatment-coded indicator per level after the first (the
    reference level). The levels are fixed when the formula is parsed, so the
    number of design columns is known before the data is seen.
    """

    variable: str
    levels: list


@dataclass
class ProductTerm:
    """Interaction of two terms with more than one column between them, e.g.
    ``rcs(x, 4):z``, ``rcs(x, 4) * rcs(z, 3)`` or ``rcs(x, 4) %ia% rcs(z, 3)``.

    The columns are products of one column of ``left`` and one of ``right``,
    in the order of anofox-regression's ``TermMap``: the full tensor product
    with ``left`` varying fastest, or, when ``restricted`` (rms ``%ia%``),
    ``right`` varying fastest and stopping each run at the first pair of two
    nonlinear columns.
    """

    left: Term
    right: Term
    restricted: bool = False


# Union of all term types
Term = Union[
    SimpleTerm, InteractionTerm, PolyTerm, TransformTerm, SplineTerm, CategoricalTerm, ProductTerm
]


@dataclass
class ParsedFormula:
    """Result of parsing a formula string."""

    response: str  # The response variable (left of ~)
    terms: list[Term]  # The predictor terms (right of ~)
