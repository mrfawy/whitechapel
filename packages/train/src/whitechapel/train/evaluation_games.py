from dataclasses import dataclass, field

from whitechapel.telemetry.trace import Trace
from whitechapel.train.tally import Tally


@dataclass(frozen=True)
class EvaluationGames:
    """A run's evaluation games played (train/evaluation_matches.py): each eval
    opponent's games counted, in the run's order of them, and, when they were
    traced, each match's trace in the same order (none otherwise)."""

    tallies: list[Tally]
    traces: list[Trace] = field(default_factory=list)

    @property
    def total(self) -> Tally:
        """Every eval opponent's games together."""
        return sum(self.tallies, Tally())

    def trace(self, name: str) -> Trace | None:
        """Every match's games as one trace named `name`, numbered from 0 in the
        opponents' order; None when the matches weren't traced."""
        return Trace.joined(name, self.traces) if self.traces else None
