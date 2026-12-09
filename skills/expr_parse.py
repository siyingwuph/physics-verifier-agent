"""Safe parsing of symbolic expressions coming from an LLM.

Everything in this module treats its input as **untrusted data**. The agent
layer feeds us strings produced by a language model, so the parser must never
reach `eval`-equivalent behaviour on arbitrary attribute access or imports.

Two layers of defence:

1. A character/token whitelist applied to the raw string (`validate_source`).
2. SymPy's `parse_expr` with `global_dict` restricted to an explicit namespace,
   so a bare name cannot resolve to anything outside `ALLOWED_NAMES`.

`parse_expr` is built on `compile`/`eval` internally, which is why layer 1
exists: we reject dunder names, attribute access and statement keywords before
SymPy ever sees the string.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    standard_transformations,
)

__all__ = [
    "ParseError",
    "ALLOWED_NAMES",
    "validate_source",
    "parse_scalar",
    "parse_matrix",
    "build_symbols",
]


class ParseError(ValueError):
    """Raised when a string is rejected or cannot be parsed into SymPy."""


# --- layer 2: the only names a parsed expression may resolve to -------------

ALLOWED_NAMES: dict[str, object] = {
    # structural
    "Matrix": sp.Matrix,
    "eye": sp.eye,
    "zeros": sp.zeros,
    "diag": sp.diag,
    # constants
    "I": sp.I,
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "Rational": sp.Rational,
    # complex / algebra
    "conjugate": sp.conjugate,
    "re": sp.re,
    "im": sp.im,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    # trig / hyperbolic
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    # misc analysis
    "Sum": sp.Sum,
    "factorial": sp.factorial,
    "Min": sp.Min,
    "Max": sp.Max,
    # Required by SymPy's own transformations: auto_symbol emits Symbol(...)
    # for undeclared names and auto_number emits Integer/Float/Rational.
    # Omitting these makes parse_expr fail with NameError.
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
}

# --- layer 1: raw-string rejection rules -----------------------------------

_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"__", "dunder names are not allowed"),
    (r"(?<![0-9.])\.(?![0-9])", "attribute access is not allowed"),
    (r"\blambda\b", "lambda is not allowed"),
    (r"\bimport\b", "import is not allowed"),
    (r"\bexec\b|\beval\b|\bcompile\b", "code execution is not allowed"),
    (r"\bopen\b|\bglobals\b|\blocals\b|\bgetattr\b|\bsetattr\b", "builtins are not allowed"),
    (r"[;:]", "statements and slices are not allowed"),
    (r"(?<![<>!=])=(?!=)", "assignment is not allowed"),
)

# Printable subset we accept at all. Deliberately narrow.
_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^().,\[\]{}\s<>!=]*$")

_MAX_SOURCE_LEN = 4000


def validate_source(source: str) -> str:
    """Reject strings that have no business being in a physics expression.

    Returns the stripped source on success, raises :class:`ParseError` otherwise.
    """
    if not isinstance(source, str):
        raise ParseError(f"expected a string, got {type(source).__name__}")

    text = source.strip()
    if not text:
        raise ParseError("empty expression")
    if len(text) > _MAX_SOURCE_LEN:
        raise ParseError(f"expression too long ({len(text)} > {_MAX_SOURCE_LEN} chars)")
    if not _ALLOWED_CHARS.match(text):
        bad = sorted({c for c in text if not _ALLOWED_CHARS.match(c)})
        raise ParseError(f"disallowed character(s): {bad!r}")

    for pattern, reason in _FORBIDDEN_PATTERNS:
        if re.search(pattern, text):
            raise ParseError(f"rejected expression: {reason}")

    return text


def build_symbols(
    real_symbols: Iterable[str] = (),
    complex_symbols: Iterable[str] = (),
    positive_symbols: Iterable[str] = (),
) -> dict[str, sp.Symbol]:
    """Create a symbol namespace with explicit assumptions.

    Assumptions matter a lot here. ``conjugate(a)`` only simplifies to ``a``
    when ``a`` is known to be real, so a Hermiticity check on a matrix of
    assumption-free symbols is inconclusive rather than true. Callers should
    declare which symbols are real.
    """
    namespace: dict[str, sp.Symbol] = {}
    for name in complex_symbols:
        namespace[name] = sp.Symbol(name, complex=True)
    for name in real_symbols:
        namespace[name] = sp.Symbol(name, real=True)
    for name in positive_symbols:
        namespace[name] = sp.Symbol(name, positive=True, real=True)
    return namespace


# NOTE: `implicit_multiplication_application` is deliberately NOT used.
# It bundles `split_symbols`, which turns an undeclared multi-letter name like
# `hbar` into h*b*a*r. For physics input that is a silent correctness bug, so
# we require explicit `*` and keep only `^`-as-power sugar.
_TRANSFORMATIONS = standard_transformations + (convert_xor,)


def _parse(source: str, symbols: Mapping[str, sp.Symbol] | None) -> sp.Expr:
    text = validate_source(source)
    global_dict = dict(ALLOWED_NAMES)
    if symbols:
        global_dict.update(symbols)
    try:
        return parse_expr(
            text,
            global_dict=global_dict,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except ParseError:
        raise
    except Exception as exc:  # SympifyError, SyntaxError, TokenError, ...
        raise ParseError(f"could not parse {source!r}: {exc}") from exc


def parse_scalar(source: str, symbols: Mapping[str, sp.Symbol] | None = None) -> sp.Expr:
    """Parse a scalar expression such as ``"hbar*omega/2"``."""
    expr = _parse(source, symbols)
    if isinstance(expr, sp.MatrixBase):
        raise ParseError("expected a scalar expression, got a matrix")
    return expr


def parse_matrix(source: str, symbols: Mapping[str, sp.Symbol] | None = None) -> sp.Matrix:
    """Parse a matrix expression such as ``"[[E1, V],[V, E2]]"``.

    Accepts both bare nested lists and an explicit ``Matrix([[...]])`` call.
    """
    expr = _parse(source, symbols)
    if isinstance(expr, sp.MatrixBase):
        return sp.Matrix(expr)
    try:
        matrix = sp.Matrix(expr)
    except Exception as exc:
        raise ParseError(f"expected a matrix, got {type(expr).__name__}: {exc}") from exc
    if matrix.rows == 0 or matrix.cols == 0:
        raise ParseError("matrix has a zero dimension")
    return matrix
