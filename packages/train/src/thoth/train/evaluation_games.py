from dataclasses import dataclass, field

from thoth.telemetry.trace import Trace
from thoth.train.seat_games import SeatGames
from thoth.train.tally import Tally


@dataclass(frozen=True)
class EvaluationGames:
    """A run's evaluation games played (train/evaluation_matches.py): each eval
    opponent's games counted, in the run's order of them, and each seat's
    (by its value: the run's side, or in a symmetric game either seat), every
    tally as the run's side counts it (Tally.seenFrom); when they were
    traced, each match's trace in the same order (none otherwise); and each
    eval opponent's games from each seat apart, as the game counts them
    (SeatGames), the records a league keeps of its players' games."""

    tallies: list[Tally]
    traces: list[Trace] = field(default_factory=list)
    seats: dict[str, Tally] = field(default_factory=dict)
    seated: list[SeatGames] = field(default_factory=list)

    @property
    def total(self) -> Tally:
        """Every eval opponent's games together."""
        return sum(self.tallies, Tally())

    def trace(self, name: str) -> Trace | None:
        """Every match's games as one trace named `name`, numbered from 0 in the
        opponents' order; None when the matches weren't traced."""
        return Trace.joined(name, self.traces) if self.traces else None
