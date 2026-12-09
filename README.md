# Physics Verifier Agent

An offline, reproducible demonstration of **generate → project/verify → revise →
distill** for scientific reasoning. It addresses a concrete LLM failure mode:
a derivation can sound coherent while violating dimensions, Hermiticity, or an
algebraic identity.

No API key or network access is required. The local generator deliberately
emits a flawed first draft so the complete correction loop is observable.

## Quantum-to-agent mapping

| Quantum reasoning analogy | Agent system |
|---|---|
| Superposition of candidate paths | Generator proposes a derivation |
| Projection measurement | Critic applies deterministic symbolic checks |
| Failed measurement / collapse | Structured error trace rejects the draft |
| Re-evolution | Generator revises using the trace |
| Accepted state | Verified sample is written to the SFT dataset |

The analogy is explanatory, not a claim that the agent performs quantum
computation. The engineering contribution is the hard boundary between
probabilistic generation and deterministic verification.

## Supported skills

- **Dimensional analysis** with Pint.
- **Hamiltonian Hermiticity** via `H - H.conjugate().T` and SymPy assumptions.
- **Exact 2×2 eigenvalues** using symbolic characteristic-polynomial solving.
- **Symbolic identity checking** by simplification.
- **Safe expression parsing** with token rejection and an explicit SymPy name
  allowlist. Generator output is treated as untrusted input.

## Architecture

```text
question
   │
   ▼
OfflineGeneratorAgent ── structured draft + claims
   │
   ▼
CriticAgent ── PhysicsMathVerifier (SymPy + Pint)
   │                       │
   │ failed               │ passed
   ▼                       ▼
error trace ──► revise     dataset/verified_reasoning.jsonl
```

## Layout

```text
physics-verifier-agent/
├── README.md
├── requirements.txt
├── skills/
│   ├── expr_parse.py
│   └── physics_math_verifier.py
├── agents/
│   ├── generator.py
│   └── critic.py
├── orchestrator.py
├── dataset/
├── examples/run_demo.py
├── tests/test_verifier.py
└── app.py
```

## Run

```bash
pip install -r requirements.txt
python orchestrator.py
python examples/run_demo.py
streamlit run app.py
```

The Streamlit interface shows each draft, every verifier result, the error
trace, and the corrected answer. Successful records are appended as JSON Lines
to `dataset/verified_reasoning.jsonl`; failed records are never distilled.

## Test

```bash
python -m pytest -q
```

Tests cover correct and incorrect dimensions, Hermiticity, exact eigenvalues,
symbolic identities, parser injection rejection, revision, and dataset output.

## Extending to an LLM

Keep `CriticAgent`, `PhysicsMathVerifier`, and `VerificationPipeline` unchanged.
Replace `OfflineGeneratorAgent.generate(question, feedback)` with an OpenAI,
AutoGen, LangChain, or local-model adapter that returns the same structured
`Draft`. This keeps model-dependent generation separate from the formal trust
boundary.

## Scope

- Dimensional checks operate on explicit unit expressions, not arbitrary
  natural-language equations.
- Symbolic truth depends on declared assumptions. For example, an off-diagonal
  symbol must be declared real for `[[E1,V],[V,E2]]` to be provably Hermitian.
- The offline generator is a deterministic demonstration, not a general
  physics language model. The verifier and orchestration contracts are the
  reusable parts.
