from dataclasses import dataclass
from typing import Any

from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class Evaluation:
    """One evaluation of a run (train/evaluation_log.py): after `decisions` of
    the learner's, its record against each eval opponent, by the opponent's
    label (WeightedOpponent.label), in the run's order of them; `total` is all
    their games together, the run's rate. A selection reads a run's per
    opponent (showdown's table, a shaper selection's report)."""

    decisions: int
    opponents: dict[str, WinRecord]

    @property
    def total(self) -> WinRecord:
        """Every eval opponent's games together."""
        return sum(self.opponents.values(), WinRecord(0, 0))

    def record(self) -> dict[str, Any]:
        """The evaluation as plain values, for a selection's records on disk."""
        return {
            "decisions": self.decisions,
            "opponents": {label: [record.wins, record.games] for label, record in self.opponents.items()},
        }

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "Evaluation":
        """An evaluation `record` wrote."""
        opponents = {label: WinRecord(wins, games) for label, (wins, games) in record["opponents"].items()}
        return cls(record["decisions"], opponents)
