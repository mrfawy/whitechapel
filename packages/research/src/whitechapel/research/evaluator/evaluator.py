from typing import Protocol

from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.verdict import Verdict


class Evaluator(Protocol):
    """Did a population's player get better? One verdict per population (doc/universal-trainer.md, "Evaluator")."""

    def evaluate(self, unit: Unit) -> tuple[Verdict, ...]: ...

    def standing(self) -> dict[str, str]:
        """Each population's player a change decided now must beat: its
        deployment pick (none before its first main)."""
        ...

    def judgeChange(self, before: dict[str, str], seed: int) -> tuple[Verdict, ...]:
        """A change's verdicts at the end of its trial: each population's latest
        main against its player in `before` (doc/league-step-by-step.md, "The
        research loop on top")."""
        ...
