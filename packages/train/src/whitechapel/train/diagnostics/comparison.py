from dataclasses import dataclass

from whitechapel.train.diagnostics.difference import Difference
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class Comparison:
    """A paired test's answer: each player's record on the same games, the
    noise of their difference (two standard errors), the verdict, and why it
    stopped (the signal was clear, it was level within the margin, or the cap)."""

    candidate: WinRecord
    incumbent: WinRecord
    noise: float
    difference: Difference
    stopped: str

    @property
    def gap(self) -> float:
        """The candidate's win rate minus the incumbent's."""
        return self.candidate.rate - self.incumbent.rate

    def line(self) -> str:
        return (
            f"{self.difference.value}: {self.candidate.rate:.1%} against {self.incumbent.rate:.1%} "
            f"(± {self.noise:.1%}) over {self.candidate.games} games each; stopped: {self.stopped}"
        )
