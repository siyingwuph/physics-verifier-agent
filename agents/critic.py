"""Critic agent that projects a generated draft onto verified claims."""

from __future__ import annotations

from skills import PhysicsMathVerifier


class CriticAgent:
    def __init__(self, verifier: PhysicsMathVerifier | None = None) -> None:
        self.verifier = verifier or PhysicsMathVerifier()

    def review(self, draft: dict) -> dict:
        checks = [self.verifier.verify_claim(claim).to_dict() for claim in draft.get("claims", [])]
        passed = bool(checks) and all(check["passed"] for check in checks)
        errors = [check["message"] for check in checks if not check["passed"]]
        if not checks:
            errors.append("Generator produced no machine-verifiable claims.")
        return {"passed": passed, "checks": checks, "errors": errors}
