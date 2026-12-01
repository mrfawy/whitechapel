from enum import Enum

from rl.side import Side


class Metric(str, Enum):
    """What a training run measures its learner by (doc/rl-review.md R6.1)."""

    win = "win"  # the learner's win rate
    arrest = "arrest"  # the share of games that end in Jack's arrest

    @property
    def rateKey(self) -> str:
        """The rate's name in a checkpoint's meta and in TensorBoard (eval/<rateKey>)."""
        return f"{self.value}_rate"

    def rate(self, side: Side, finished: int, jackWins: int, arrests: int) -> float:
        """The rate from counts of finished games, Jack's wins and arrests; 0 before any game."""
        if not finished:
            return 0.0
        if self == Metric.arrest:
            return arrests / finished
        wins = jackWins if side == Side.jack else finished - jackWins
        return wins / finished
