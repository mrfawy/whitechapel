from dataclasses import dataclass, field

from whitechapel.telemetry.trace import Trace
from whitechapel.train.tally import Tally


@dataclass(frozen=True)
class EvaluationGames:
    """An evaluation played as matches (train/match_evaluation.py): each eval
    opponent's games counted, in the run's order of them, and, with the run's
    telemetry on, each match's trace in the same order (none without it)."""

    tallies: list[Tally]
    traces: list[Trace] = field(default_factory=list)

    def trace(self, name: str) -> Trace | None:
        """Every match's games as one trace named `name`, numbered from 0 in the
        opponents' order; None when the matches weren't traced."""
        return Trace.joined(name, self.traces) if self.traces else None
