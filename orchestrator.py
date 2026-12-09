"""Generate -> verify -> feed back -> revise -> distill."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from agents import CriticAgent, OfflineGeneratorAgent


@dataclass
class Attempt:
    number: int
    draft: dict
    review: dict


class VerificationPipeline:
    def __init__(self, dataset_dir: str | Path | None = None, max_attempts: int = 3) -> None:
        self.generator = OfflineGeneratorAgent()
        self.critic = CriticAgent()
        self.max_attempts = max_attempts
        self.dataset_dir = Path(dataset_dir or Path(__file__).parent / "dataset")

    def run(self, question: str, *, save: bool = True) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        feedback: list[str] = []
        attempts: list[Attempt] = []
        for number in range(1, self.max_attempts + 1):
            draft = self.generator.generate(question, feedback).to_dict()
            review = self.critic.review(draft)
            attempts.append(Attempt(number, draft, review))
            if review["passed"]:
                break
            feedback = review["errors"]

        verified = attempts[-1].review["passed"]
        record = {
            "question": question,
            "reasoning": attempts[-1].draft["reasoning"],
            "answer": attempts[-1].draft["answer"],
            "verified": verified,
            "attempts": [asdict(attempt) for attempt in attempts],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if save and verified:
            self._save(record)
        return record

    def _save(self, record: dict) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        output = self.dataset_dir / "verified_reasoning.jsonl"
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    pipeline = VerificationPipeline()
    result = pipeline.run("Verify that a two-level Hamiltonian is Hermitian and find its eigenvalues")
    print(json.dumps(result, indent=2, ensure_ascii=False))
