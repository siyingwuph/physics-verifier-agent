from pathlib import Path

from orchestrator import VerificationPipeline
from skills.expr_parse import ParseError, parse_scalar
from skills.physics_math_verifier import PhysicsMathVerifier


def test_dimension_check_accepts_energy_and_rejects_force():
    verifier = PhysicsMathVerifier()
    assert verifier.check_dimensions("joule", "kilogram*meter**2/second**2").passed
    assert not verifier.check_dimensions("joule", "kilogram*meter/second**2").passed


def test_hermiticity_uses_symbol_assumptions():
    verifier = PhysicsMathVerifier()
    good = verifier.check_hermitian(
        "[[E1, V], [V, E2]]", real_symbols=["E1", "E2", "V"]
    )
    bad = verifier.check_hermitian(
        "[[E1, V], [2*V, E2]]", real_symbols=["E1", "E2", "V"]
    )
    assert good.passed
    assert not bad.passed


def test_two_by_two_eigenvalues_are_exact():
    result = PhysicsMathVerifier().solve_eigenvalues(
        "[[E1, V], [V, E2]]", real_symbols=["E1", "E2", "V"]
    )
    assert result.passed
    assert len(result.details["eigenvalues"]) == 2
    assert all("E1" in value and "E2" in value for value in result.details["eigenvalues"])


def test_symbolic_identity():
    verifier = PhysicsMathVerifier()
    assert verifier.check_identity(
        "sin(2*x)", "2*sin(x)*cos(x)", real_symbols=["x"]
    ).passed
    assert not verifier.check_identity(
        "sin(2*x)", "sin(x)*cos(x)", real_symbols=["x"]
    ).passed


def test_parser_rejects_code_execution():
    try:
        parse_scalar("__import__('os')")
    except ParseError:
        pass
    else:
        raise AssertionError("unsafe expression was accepted")


def test_pipeline_revises_and_distills_verified_result(tmp_path: Path):
    result = VerificationPipeline(dataset_dir=tmp_path).run(
        "Verify a two-level Hamiltonian and find its eigenvalues"
    )
    assert result["verified"]
    assert len(result["attempts"]) == 2
    assert not result["attempts"][0]["review"]["passed"]
    assert result["attempts"][1]["review"]["passed"]
    output = tmp_path / "verified_reasoning.jsonl"
    assert output.exists()
    assert '"verified": true' in output.read_text(encoding="utf-8")
