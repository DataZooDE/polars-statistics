"""Formula parsing module for R-style regression formulas.

This module provides formula parsing for regression models, supporting:
- Main effects: 'y ~ x1 + x2'
- Interactions: 'y ~ x1:x2' (product only) or 'y ~ x1 * x2' (main + interaction)
- Polynomials: 'y ~ poly(x, 2)' (centered) or 'y ~ poly(x, 2, raw=True)'
- Transforms: 'y ~ I(x^2)'
- Regression splines: 'y ~ rcs(x, 4) + lsp(z, c(0, 1)) + bs(w, 5)'
- Term structure: Terms.from_formula('y ~ rcs(x, 4) + z')

Example
-------
>>> from polars_statistics.formula import FormulaParser, expand_terms_to_expressions
>>>
>>> parser = FormulaParser()
>>> parsed = parser.parse("y ~ x1 + x2 + x1:x2")
>>> print(parsed.response)  # 'y'
>>> print(len(parsed.terms))  # 3
>>>
>>> expressions, names = expand_terms_to_expressions(parsed.terms)
>>> print(names)  # ['x1', 'x2', 'x1:x2']
"""

from polars_statistics.formula.expander import expand_terms_to_expressions
from polars_statistics.formula.model_terms import TermInfo, Terms, terms
from polars_statistics.formula.parser import FormulaParser
from polars_statistics.formula.terms import (
    InteractionTerm,
    ParsedFormula,
    PolyTerm,
    SimpleTerm,
    SplineTerm,
    Term,
    TransformTerm,
)

__all__ = [
    "FormulaParser",
    "expand_terms_to_expressions",
    "ParsedFormula",
    "Term",
    "SimpleTerm",
    "InteractionTerm",
    "PolyTerm",
    "TransformTerm",
    "SplineTerm",
    "Terms",
    "TermInfo",
    "terms",
]
