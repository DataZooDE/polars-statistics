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


# Union of all term types
Term = Union[SimpleTerm, InteractionTerm, PolyTerm, TransformTerm, SplineTerm]


@dataclass
class ParsedFormula:
    """Result of parsing a formula string."""

    response: str  # The response variable (left of ~)
    terms: list[Term]  # The predictor terms (right of ~)
