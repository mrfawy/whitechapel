from typing import Protocol

from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.decision import Decision


class Crew(Protocol):
    """Judges the trend, decides the next unit and makes its change (a commit) (doc/universal-trainer.md, "Crew")."""

    def decide(self, briefing: Briefing) -> Decision: ...
