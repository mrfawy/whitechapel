from dataclasses import dataclass

from whitechapel.train.estimate import Estimate
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class RoundRecord:
    """One finished round of a warm-up (doc/imitation-learning.md): its number,
    the epochs it trained, the decisions recorded so far, and how often the
    student's likeliest move was the teacher's on the round's held-out decisions
    (`agreed` of `held`): from round 2 on, decisions of its own games."""

    number: int
    epochs: int
    decisions: int
    agreed: int
    held: int

    @property
    def agreement(self) -> Estimate:
        """The held-out agreement, with its noise."""
        return WinRecord(float(self.agreed), self.held).estimate()
