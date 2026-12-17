"""Expand parsed formula terms to Polars expressions."""

from __future__ import annotations

import polars as pl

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


def expand_terms_to_expressions(terms: list[Term]) -> tuple[list[pl.Expr], list[str]]:
    """Convert parsed terms to Polars expressions and term names.

    Parameters
    ----------
    terms : List[Term]
        List of parsed terms from FormulaParser

    Returns
    -------
    Tuple[List[pl.Expr], List[str]]
        (expressions, term_names) - parallel lists of Polars expressions
        and their corresponding string names for output
    """
    expressions: list[pl.Expr] = []
    names: list[str] = []

    for term in terms:
        term_exprs, term_names = _expand_single_term(term)
        expressions.extend(term_exprs)
        names.extend(term_names)

    return expressions, names


def _expand_single_term(term: Term) -> tuple[list[pl.Expr], list[str]]:
    """Expand a single term to expressions and names."""
    if isinstance(term, SimpleTerm):
        return _expand_simple(term)
    elif isinstance(term, InteractionTerm):
        return _expand_interaction(term)
    elif isinstance(term, PolyTerm):
        return _expand_poly(term)
    elif isinstance(term, TransformTerm):
        return _expand_transform(term)
    elif isinstance(term, SplineTerm):
        return _expand_spline(term)
    elif isinstance(term, CategoricalTerm):
        return _expand_categorical(term)
    elif isinstance(term, ProductTerm):
        return _expand_product(term)
    else:
        raise TypeError(f"Unknown term type: {type(term)}")


def _expand_simple(term: SimpleTerm) -> tuple[list[pl.Expr], list[str]]:
    """Expand a simple term like 'x1'."""
    expr = pl.col(term.name).cast(pl.Float64)
    return [expr], [term.name]


def _expand_interaction(term: InteractionTerm) -> tuple[list[pl.Expr], list[str]]:
    """Expand an interaction term like 'x1:x2'.

    Creates the product of all variables.
    """
    # Build product expression
    expr = pl.col(term.variables[0]).cast(pl.Float64)
    for var in term.variables[1:]:
        expr = expr * pl.col(var).cast(pl.Float64)

    name = ":".join(term.variables)
    return [expr], [name]


def _expand_poly(term: PolyTerm) -> tuple[list[pl.Expr], list[str]]:
    """Expand a polynomial term like 'poly(x, 2)'.

    For raw=False (default): Centers each polynomial term for partial orthogonalization.
    For raw=True: Uses raw polynomial terms (x, x^2, x^3, ...).

    Centering is computed using .mean() which works per-group in over()/group_by().
    """
    expressions: list[pl.Expr] = []
    names: list[str] = []

    base = pl.col(term.variable).cast(pl.Float64)

    for d in range(1, term.degree + 1):
        if d == 1:
            if term.raw:
                expr = base
            else:
                # Center the first term
                expr = base - base.mean()
            name = term.variable
        else:
            powered = base.pow(d)
            if term.raw:
                expr = powered
            else:
                # Center higher degree terms
                expr = powered - powered.mean()
            name = f"I({term.variable}^{d})"

        expressions.append(expr)
        names.append(name)

    return expressions, names


def _expand_transform(term: TransformTerm) -> tuple[list[pl.Expr], list[str]]:
    """Expand an explicit transform like 'I(x^2)'."""
    expr = pl.col(term.variable).cast(pl.Float64).pow(term.power)
    name = f"I({term.variable}^{term.power})"
    return [expr], [name]


def spline_column_names(term: SplineTerm) -> list[str]:
    """Design column names of a spline term (rms-style ``x``, ``x'``, ... for
    ``rcs`` / ``lsp``; ``x_sp_0``, ``x_sp_1``, ... for ``bs``)."""
    opts = term.options
    var = term.variable
    if term.kind == "rcs":
        knots = opts.get("knots")
        k = len(set(knots)) if knots is not None else int(opts.get("n_knots", 5))
        return [var + "'" * j for j in range(k - 1)]
    if term.kind == "lsp":
        k = len(set(opts["knots"]))
        return [var + "'" * j for j in range(k + 1)]
    knots = opts.get("knots")
    m = len(knots) if knots is not None else int(opts.get("n_knots", 5))
    degree = int(opts.get("degree", 3))
    periodic = str(opts.get("extrapolation", "constant")).lower() == "periodic"
    n = m - 1 if periodic else m + degree - 1
    if not opts.get("include_bias", False):
        n -= 1
    return [f"{var}_sp_{j}" for j in range(n)]


def spline_nonlinear(term: SplineTerm) -> list[bool]:
    """Nonlinear flags of a spline term's columns (rms: all but the linear
    column of ``rcs`` / ``lsp``; every B-spline column)."""
    names = spline_column_names(term)
    if term.kind == "bs":
        return [True] * len(names)
    return [j > 0 for j in range(len(names))]


def _expand_spline(term: SplineTerm) -> tuple[list[pl.Expr], list[str]]:
    """Expand ``rcs(x, k)`` / ``lsp(x, knots)`` / ``bs(x, ...)`` to one
    expression per basis column (knots placed per group when data-driven)."""
    from polars_statistics.exprs.splines import bspline, lsp, rcs

    col = pl.col(term.variable)
    opts = dict(term.options)
    if term.kind == "rcs":
        basis = rcs(col, **opts)
    elif term.kind == "lsp":
        basis = lsp(col, **opts)
    else:
        basis = bspline(col, **opts)
    names = spline_column_names(term)
    return [basis.struct.field(n) for n in names], names


def term_nonlinear(term: Term, n: int) -> list[bool]:
    """Per design column of ``term``: whether it belongs to the term's
    nonlinear component (the rms ``Nonlinear`` sub-test). ``n`` is the
    term's number of columns."""
    if isinstance(term, SplineTerm):
        return spline_nonlinear(term)
    if isinstance(term, PolyTerm):
        return [j > 0 for j in range(n)]
    if isinstance(term, ProductTerm):
        return [a or b for a, b in _product_flags(term)]
    return [False] * n


def _level_label(level: object) -> str:
    if isinstance(level, float) and level.is_integer():
        return str(int(level))
    return str(level)


def _expand_categorical(term: CategoricalTerm) -> tuple[list[pl.Expr], list[str]]:
    """``cat(g, levels)``: one 0/1 indicator per non-reference level (null
    where ``g`` is null), named rms-style ``g=level``."""
    numeric = not isinstance(term.levels[0], str)
    col = pl.col(term.variable).cast(pl.Float64 if numeric else pl.String)
    exprs: list[pl.Expr] = []
    names: list[str] = []
    for level in term.levels[1:]:
        exprs.append((col == level).cast(pl.Float64))
        names.append(f"{term.variable}={_level_label(level)}")
    return exprs, names


def _product_pairs(term: ProductTerm) -> list[tuple[int, int]]:
    """Column pairs ``(i of left, j of right)`` of an interaction, in
    anofox-regression ``TermMap`` order."""
    _, left_names = _expand_single_term(term.left)
    _, right_names = _expand_single_term(term.right)
    nl_a = term_nonlinear(term.left, len(left_names))
    nl_b = term_nonlinear(term.right, len(right_names))
    if term.restricted:
        pairs = []
        for i, a in enumerate(nl_a):
            for j, b in enumerate(nl_b):
                if a and b:
                    break
                pairs.append((i, j))
        return pairs
    return [(i, j) for j in range(len(nl_b)) for i in range(len(nl_a))]


def _product_flags(term: ProductTerm) -> list[tuple[bool, bool]]:
    _, left_names = _expand_single_term(term.left)
    _, right_names = _expand_single_term(term.right)
    nl_a = term_nonlinear(term.left, len(left_names))
    nl_b = term_nonlinear(term.right, len(right_names))
    return [(nl_a[i], nl_b[j]) for i, j in _product_pairs(term)]


def _expand_product(term: ProductTerm) -> tuple[list[pl.Expr], list[str]]:
    """Products of one column of each factor, named ``a:b``."""
    left_exprs, left_names = _expand_single_term(term.left)
    right_exprs, right_names = _expand_single_term(term.right)
    exprs: list[pl.Expr] = []
    names: list[str] = []
    for i, j in _product_pairs(term):
        exprs.append(left_exprs[i] * right_exprs[j])
        names.append(f"{left_names[i]}:{right_names[j]}")
    return exprs, names
