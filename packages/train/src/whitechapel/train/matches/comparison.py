from dataclasses import dataclass

from whitechapel.train.matches.difference import Difference
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class Comparison:
    """A stopping rule's answer (matches/paired_rule.py, matches/precision_rule.py):
    the candidate's record, the incumbent's on the same games (None when the
    candidate was measured alone), the noise (two standard errors of their
    difference, or of the candidate's rate alone), the verdict (level for a
    player measured alone: there is nothing to differ from), and why it stopped."""

    candidate: WinRecord
    incumbent: WinRecord | None
    noise: float
    difference: Difference
    stopped: str

    def line(self) -> str:
        against = f" against {self.incumbent.rate:.1%}" if self.incumbent is not None else ""
        return (
            f"{self.difference.value}: {self.candidate.rate:.1%}{against} (± {self.noise:.1%}) over "
            f"{self.candidate.games} games each; stopped: {self.stopped}"
        )
