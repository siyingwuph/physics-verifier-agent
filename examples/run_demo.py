from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator import VerificationPipeline


questions = [
    "Verify that a two-level Hamiltonian is Hermitian and find its eigenvalues.",
    "Check the dimensions of the classical kinetic-energy formula.",
    "Verify the double-angle identity for sine.",
]

pipeline = VerificationPipeline()
for question in questions:
    result = pipeline.run(question)
    print(json.dumps(result, indent=2, ensure_ascii=False))
