"""Offline physics generator with deterministic revision templates.

The interface intentionally mirrors an LLM agent (`generate(question, feedback)`).
Replace this class with an API-backed implementation later without changing the
critic or orchestration loop.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Draft:
    reasoning: str
    answer: str
    claims: list[dict]

    def to_dict(self) -> dict:
        return {"reasoning": self.reasoning, "answer": self.answer, "claims": self.claims}


class OfflineGeneratorAgent:
    """Generate locally from three supported physics problem families."""

    def generate(self, question: str, feedback: list[str] | None = None) -> Draft:
        text = question.lower()
        revised = bool(feedback)
        if any(token in text for token in ("hermit", "厄米", "hamilton")):
            return self._two_level(revised)
        if any(token in text for token in ("dimension", "量纲", "kinetic", "动能")):
            return self._kinetic_energy(revised)
        if any(token in text for token in ("eigen", "本征", "能级", "two-level", "二能级")):
            return self._two_level(revised)
        return self._identity_demo(revised)

    def _two_level(self, revised: bool) -> Draft:
        matrix = "[[E1, V], [V, E2]]" if revised else "[[E1, V], [2*V, E2]]"
        reasoning = (
            "Let H=[[E1,V],[V,E2]], with E1, E2 and V real. "
            "Hermiticity follows from equal real off-diagonal entries. "
            "Solving det(H-lambda I)=0 gives the two exact energies."
            if revised
            else
            "Take H=[[E1,V],[2V,E2]] and assume it is Hermitian; then solve its characteristic polynomial."
        )
        claims = [
            {"type": "hermiticity", "matrix": matrix, "real_symbols": ["E1", "E2", "V"]},
            {"type": "eigenvalues", "matrix": matrix, "real_symbols": ["E1", "E2", "V"]},
        ]
        answer = (
            "E_plus/minus=(E1+E2)/2 +/- sqrt((E1-E2)^2+4V^2)/2"
            if revised
            else "E_plus/minus=(E1+E2)/2 +/- sqrt((E1-E2)^2+8V^2)/2"
        )
        return Draft(reasoning, answer, claims)

    def _kinetic_energy(self, revised: bool) -> Draft:
        rhs_unit = "kilogram * meter / second**2" if not revised else "kilogram * meter**2 / second**2"
        reasoning = (
            "Kinetic energy is T=mv^2/2. Its dimensions are M(L/T)^2=ML^2T^-2, equal to joule."
            if revised
            else "Kinetic energy is T=mv/2, which is asserted to have force units."
        )
        claims = [{"type": "dimensions", "lhs_unit": "joule", "rhs_unit": rhs_unit}]
        return Draft(reasoning, "T = m*v**2/2" if revised else "T = m*v/2", claims)

    def _identity_demo(self, revised: bool) -> Draft:
        rhs = "2*sin(x)*cos(x)" if revised else "sin(x)*cos(x)"
        return Draft(
            "Use the double-angle identity for sine.",
            "sin(2*x) = 2*sin(x)*cos(x)" if revised else "sin(2*x) = sin(x)*cos(x)",
            [{"type": "identity", "lhs": "sin(2*x)", "rhs": rhs, "real_symbols": ["x"]}],
        )
