from typing import Protocol

from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.verdict import Verdict


class Evaluator(Protocol):
    """Did a population's player get better? One verdict per population (doc/universal-trainer.md, "Evaluator")."""

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]: ...
