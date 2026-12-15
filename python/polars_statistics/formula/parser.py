"""Formula parser for R-style regression formulas."""

from __future__ import annotations

import re

from polars_statistics.formula.terms import (
    InteractionTerm,
    ParsedFormula,
    PolyTerm,
    SimpleTerm,
    SplineTerm,
    Term,
    TransformTerm,
)

SPLINE_FUNCTIONS = ("rcs", "lsp", "bs")
_SPLINE_CALL = re.compile(r"\b(rcs|lsp|bs)\s*\(")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    """Split ``s`` on ``sep`` outside parentheses / brackets."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in s:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        if char == sep and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [p.strip() for p in parts]


def _parse_value(text: str, where: str):
    """A spline argument: number, ``c(...)`` / ``[...]`` list, bool or string."""
    t = text.strip()
    if (t.startswith("c(") and t.endswith(")")) or (t.startswith("[") and t.endswith("]")):
        inner = t[2:-1] if t.startswith("c(") else t[1:-1]
        items = [v for v in _split_top_level(inner) if v]
        values = []
        for v in items:
            if not _NUMBER.match(v):
                raise ValueError(f"{where}: knot {v!r} is not a number")
            values.append(float(v))
        return values
    if _NUMBER.match(t):
        return float(t) if any(ch in t for ch in ".eE") else int(t)
    if t in ("True", "TRUE", "T"):
        return True
    if t in ("False", "FALSE", "F"):
        return False
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    raise ValueError(f"{where}: cannot parse argument {t!r}")


def _closing_paren(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced parentheses in {s!r}")


_SPLINE_KEYWORDS = {
    "rcs": {"n_knots", "nk", "knots", "norm", "fractied"},
    "lsp": {"knots"},
    "bs": {"n_knots", "degree", "knots", "knot_placement", "extrapolation", "include_bias"},
}


def parse_spline_term(term_str: str) -> SplineTerm | None:
    """Parse ``rcs(x, 4)``, ``rcs(x, c(1, 2, 3))``, ``lsp(x, c(0, 1))`` or
    ``bs(x, 5, 3)`` into a :class:`SplineTerm`; None if ``term_str`` is not a
    single spline call."""
    m = _SPLINE_CALL.match(term_str)
    if m is None:
        return None
    open_idx = m.end() - 1
    if _closing_paren(term_str, open_idx) != len(term_str) - 1:
        return None
    kind = m.group(1)
    where = f"{kind}() term {term_str!r}"
    args = [a for a in _split_top_level(term_str[open_idx + 1 : -1]) if a]
    if not args or not re.match(r"^[A-Za-z_]\w*$", args[0]):
        raise ValueError(f"{where}: the first argument must be a column name")
    variable = args[0]
    positional: list = []
    options: dict = {}
    for a in args[1:]:
        km = re.match(r"^(\w+)\s*=(?!=)\s*(.+)$", a)
        if km:
            key = km.group(1)
            if key not in _SPLINE_KEYWORDS[kind]:
                raise ValueError(f"{where}: unknown argument {key!r}")
            options["n_knots" if key == "nk" else key] = _parse_value(km.group(2), where)
        else:
            if options:
                raise ValueError(f"{where}: positional argument after a keyword")
            positional.append(_parse_value(a, where))
    if kind == "rcs":
        if len(positional) > 1:
            raise ValueError(f"{where}: expected rcs(x, n_knots | c(knots), ...)")
        if positional:
            key = "knots" if isinstance(positional[0], list) else "n_knots"
            options[key] = positional[0]
    elif kind == "lsp":
        if len(positional) > 1:
            raise ValueError(f"{where}: expected lsp(x, c(knots))")
        if positional:
            v = positional[0]
            options["knots"] = v if isinstance(v, list) else [float(v)]
        if not options.get("knots"):
            raise ValueError(f"{where}: lsp needs knots, e.g. lsp(x, c(1, 2))")
    else:
        if len(positional) > 2:
            raise ValueError(f"{where}: expected bs(x, n_knots | c(knots), degree, ...)")
        if positional:
            key = "knots" if isinstance(positional[0], list) else "n_knots"
            options[key] = positional[0]
        if len(positional) == 2:
            options["degree"] = positional[1]
        # A formula model has an intercept: drop the bias column by default.
        options.setdefault("include_bias", False)
    for key in ("n_knots", "degree", "norm"):
        if key in options:
            v = options[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
                raise ValueError(f"{where}: {key} must be an integer")
            options[key] = int(v)
    return SplineTerm(kind=kind, variable=variable, options=options)


class FormulaParser:
    """Parse R-style formula strings like 'y ~ x1 + x2 + x1:x2'.

    Supported syntax:
    - Main effects: 'y ~ x1 + x2'
    - Interaction only: 'y ~ x1:x2'
    - Full crossing (main + interaction): 'y ~ x1 * x2' -> x1 + x2 + x1:x2
    - Polynomial: 'y ~ poly(x, 2)' or 'y ~ poly(x, 2, raw=True)'
    - Explicit transform: 'y ~ I(x^2)'
    - Regression splines: 'y ~ rcs(x, 4)', 'y ~ rcs(x, c(1, 2, 3))',
      'y ~ lsp(x, c(0, 1))', 'y ~ bs(x, 5, 3)'
    """

    # Pattern for poly(var, degree) or poly(var, degree, raw=True/False)
    POLY_PATTERN = re.compile(
        r"poly\(\s*(\w+)\s*,\s*(\d+)\s*(?:,\s*raw\s*=\s*(True|False))?\s*\)"
    )

    # Pattern for I(var^power)
    TRANSFORM_PATTERN = re.compile(r"I\(\s*(\w+)\s*\^\s*(\d+)\s*\)")

    def parse(self, formula: str) -> ParsedFormula:
        """Parse a formula string into a ParsedFormula.

        Parameters
        ----------
        formula : str
            Formula string like 'y ~ x1 + x2 + x1:x2'

        Returns
        -------
        ParsedFormula
            Parsed formula with response variable and list of terms

        Raises
        ------
        ValueError
            If formula syntax is invalid
        """
        if "~" not in formula:
            raise ValueError("Formula must contain '~' separator (e.g., 'y ~ x1 + x2')")

        lhs, rhs = formula.split("~", 1)
        response = lhs.strip()

        if not response:
            raise ValueError("Formula must have a response variable before '~'")

        rhs = rhs.strip()
        if not rhs:
            raise ValueError("Formula must have predictor terms after '~'")

        terms = self._parse_terms(rhs)
        return ParsedFormula(response=response, terms=terms)

    def _parse_terms(self, rhs: str) -> list[Term]:
        """Parse the right-hand side into a list of terms."""
        terms: list[Term] = []

        # Split by + while respecting parentheses
        term_strings = self._split_by_plus(rhs)

        for term_str in term_strings:
            term_str = term_str.strip()
            if not term_str:
                continue

            parsed = self._parse_single_term(term_str)
            if isinstance(parsed, list):
                terms.extend(parsed)
            else:
                terms.append(parsed)

        return terms

    def _split_by_plus(self, s: str) -> list[str]:
        """Split string by '+' while respecting parentheses."""
        parts = []
        current = []
        depth = 0

        for char in s:
            if char == "(":
                depth += 1
                current.append(char)
            elif char == ")":
                depth -= 1
                current.append(char)
            elif char == "+" and depth == 0:
                parts.append("".join(current))
                current = []
            else:
                current.append(char)

        if current:
            parts.append("".join(current))

        return parts

    def _parse_single_term(self, term_str: str) -> Term | list[Term]:
        """Parse a single term string into a Term or list of Terms."""
        term_str = term_str.strip()

        # Check for rcs() / lsp() / bs()
        spline = parse_spline_term(term_str)
        if spline is not None:
            return spline
        if _SPLINE_CALL.search(term_str):
            raise ValueError(
                f"unsupported term {term_str!r}: spline terms (rcs/lsp/bs) cannot be "
                "combined with ':' or '*' yet"
            )

        # Check for poly()
        poly_match = self.POLY_PATTERN.match(term_str)
        if poly_match:
            var, degree, raw = poly_match.groups()
            return PolyTerm(variable=var, degree=int(degree), raw=(raw == "True"))

        # Check for I(x^n)
        transform_match = self.TRANSFORM_PATTERN.match(term_str)
        if transform_match:
            var, power = transform_match.groups()
            return TransformTerm(variable=var, power=int(power))

        # Check for * (full crossing) - must check before : since * has higher precedence
        if "*" in term_str:
            return self._expand_star(term_str)

        # Check for : (interaction only)
        if ":" in term_str:
            variables = [v.strip() for v in term_str.split(":")]
            return InteractionTerm(variables=variables)

        # Simple term
        return SimpleTerm(name=term_str)

    def _expand_star(self, term_str: str) -> list[Term]:
        """Expand 'x1 * x2' to [x1, x2, x1:x2].

        For 'x1 * x2 * x3', expands to:
        [x1, x2, x3, x1:x2, x1:x3, x2:x3, x1:x2:x3]
        """
        variables = [v.strip() for v in term_str.split("*")]
        terms: list[Term] = []

        # Add main effects
        for var in variables:
            terms.append(SimpleTerm(name=var))

        # Add all interaction combinations
        from itertools import combinations

        for r in range(2, len(variables) + 1):
            for combo in combinations(variables, r):
                terms.append(InteractionTerm(variables=list(combo)))

        return terms
