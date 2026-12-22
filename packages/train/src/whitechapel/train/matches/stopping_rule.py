from collections.abc import Sequence
from typing import Protocol

from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.win_record import WinRecord


class StoppingRule(Protocol):
    """When games played a batch at a time have said enough (matches/shared_games.py):
    the paired rule (two players on the same games) or the precision rule (one
    player's rate)."""

    def judged(self, records: Sequence[WinRecord], /) -> Comparison | None:
        """The answer once the records (one per player, on the same games) say
        enough; None: play on."""
        ...

    def nextBatch(self, played: int, /) -> int:
        """The next batch's games for each player, after `played` each."""
        ...
