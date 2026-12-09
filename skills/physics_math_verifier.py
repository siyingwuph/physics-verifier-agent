"""Deterministic physics checks used by the critic agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pint
import sympy as sp

from .expr_parse import ParseError, build_symbols, parse_matrix, parse_scalar


@dataclass
class VerificationResult:
    check: str
    passed: bool
    message: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PhysicsMathVerifier:
    """Verify dimensions, Hermiticity, eigenvalues, and symbolic identities."""

    def __init__(self) -> None:
        self.units = pint.UnitRegistry()

    def check_dimensions(self, lhs_unit: str, rhs_unit: str) -> VerificationResult:
        """Check whether two Pint unit expressions have equal dimensionality."""
        try:
            lhs = self.units.parse_expression(lhs_unit)
            rhs = self.units.parse_expression(rhs_unit)
            passed = lhs.dimensionality == rhs.dimensionality
            message = (
                "Dimensions agree."
                if passed
                else f"Dimension mismatch: {lhs.dimensionality} != {rhs.dimensionality}."
            )
            return VerificationResult(
                "dimensions",
                passed,
                message,
                {"lhs": str(lhs.dimensionality), "rhs": str(rhs.dimensionality)},
            )
        except (pint.errors.PintError, TypeError, ValueError) as exc:
            return VerificationResult("dimensions", False, f"Invalid unit expression: {exc}", {})

    def check_hermitian(
        self,
        matrix: str,
        *,
        real_symbols: list[str] | None = None,
        complex_symbols: list[str] | None = None,
    ) -> VerificationResult:
        """Prove H = H^dagger element by element under explicit assumptions."""
        symbols = build_symbols(real_symbols or (), complex_symbols or ())
        try:
            hamiltonian = parse_matrix(matrix, symbols)
            if hamiltonian.rows != hamiltonian.cols:
                return VerificationResult(
                    "hermiticity", False, "A Hermitian matrix must be square.",
                    {"shape": list(hamiltonian.shape)},
                )
            delta = hamiltonian - hamiltonian.conjugate().T
            simplified = delta.applyfunc(sp.simplify)
            passed = all(value == 0 for value in simplified)
            message = "H equals its conjugate transpose." if passed else "H - H^dagger is nonzero."
            return VerificationResult(
                "hermiticity",
                passed,
                message,
                {"matrix": str(hamiltonian), "difference": str(simplified)},
            )
        except ParseError as exc:
            return VerificationResult("hermiticity", False, f"Matrix parse failed: {exc}", {})

    def solve_eigenvalues(
        self,
        matrix: str,
        *,
        real_symbols: list[str] | None = None,
        complex_symbols: list[str] | None = None,
    ) -> VerificationResult:
        """Return exact eigenvalues for a 2x2 symbolic matrix."""
        symbols = build_symbols(real_symbols or (), complex_symbols or ())
        try:
            value = parse_matrix(matrix, symbols)
            if value.shape != (2, 2):
                return VerificationResult(
                    "eigenvalues", False, "Eigenvalue skill accepts exactly a 2x2 matrix.",
                    {"shape": list(value.shape)},
                )
            eigenvalues: list[str] = []
            for eigenvalue, multiplicity in value.eigenvals().items():
                eigenvalues.extend([str(sp.simplify(eigenvalue))] * int(multiplicity))
            return VerificationResult(
                "eigenvalues", True, "Exact eigenvalues computed.",
                {"eigenvalues": sorted(eigenvalues)},
            )
        except (ParseError, NotImplementedError) as exc:
            return VerificationResult("eigenvalues", False, f"Eigenvalue calculation failed: {exc}", {})

    def check_identity(
        self,
        lhs: str,
        rhs: str,
        *,
        real_symbols: list[str] | None = None,
        positive_symbols: list[str] | None = None,
    ) -> VerificationResult:
        """Check lhs == rhs by symbolic simplification."""
        symbols = build_symbols(
            real_symbols=real_symbols or (), positive_symbols=positive_symbols or ()
        )
        try:
            left = parse_scalar(lhs, symbols)
            right = parse_scalar(rhs, symbols)
            difference = sp.simplify(left - right)
            passed = difference == 0
            return VerificationResult(
                "identity",
                passed,
                "Symbolic identity verified." if passed else "Symbolic expressions differ.",
                {"difference": str(difference)},
            )
        except ParseError as exc:
            return VerificationResult("identity", False, f"Expression parse failed: {exc}", {})

    def verify_claim(self, claim: Mapping[str, Any]) -> VerificationResult:
        """Dispatch a structured claim emitted by the generator."""
        kind = claim.get("type")
        if kind == "dimensions":
            return self.check_dimensions(str(claim.get("lhs_unit", "")), str(claim.get("rhs_unit", "")))
        if kind == "hermiticity":
            return self.check_hermitian(
                str(claim.get("matrix", "")),
                real_symbols=list(claim.get("real_symbols", [])),
                complex_symbols=list(claim.get("complex_symbols", [])),
            )
        if kind == "eigenvalues":
            return self.solve_eigenvalues(
                str(claim.get("matrix", "")),
                real_symbols=list(claim.get("real_symbols", [])),
                complex_symbols=list(claim.get("complex_symbols", [])),
            )
        if kind == "identity":
            return self.check_identity(
                str(claim.get("lhs", "")),
                str(claim.get("rhs", "")),
                real_symbols=list(claim.get("real_symbols", [])),
                positive_symbols=list(claim.get("positive_symbols", [])),
            )
        return VerificationResult("unknown", False, f"Unknown claim type: {kind!r}.", {})
