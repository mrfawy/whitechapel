from typing import Protocol

from whitechapel.research.contracts.gate_result import GateResult


class Gate(Protocol):
    """Lets a change through only if it keeps the harness and the rules (doc/universal-trainer.md, "Gate")."""

    def check(self, commit: str) -> GateResult: ...
