import math
from collections.abc import Sequence
from dataclasses import dataclass

from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.difference import Difference
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class PairedRule:
    """A candidate against an incumbent on the same games, played `batch` games
    each at a time until the signal is clear (doc/diagnostics.md, "The match
    probe"): their difference beyond the noise either way (better or worse), or
    the noise below `margin` with no difference beyond it (level), or `cap`
    games each (level: no difference worth finding). The noise is about two
    standard errors of the difference: each rate's half-width (Wilson's, so a
    lopsided batch never reads as noiseless; WinRecord.noise), combined as if
    the games weren't paired: the same games make it smaller than it says."""

    batch: int = 40
    margin: float = 0.05
    cap: int = 400

    def __post_init__(self):
        if self.batch < 1 or self.cap < 1:
            raise ValueError(f"a batch of {self.batch} and a cap of {self.cap}: each at least one game")

    def judged(self, records: Sequence[WinRecord]) -> Comparison | None:
        if len(records) != 2:
            raise ValueError(f"the paired rule compares two players, not {len(records)}")
        candidate, incumbent = records
        if not candidate.games:
            return None
        noise = math.hypot(candidate.noise(), incumbent.noise())
        gap = candidate.rate - incumbent.rate
        if abs(gap) > noise:
            better = Difference.better if gap > 0 else Difference.worse
            return Comparison(candidate, incumbent, noise, better, "the signal was clear")
        if noise < self.margin:
            return Comparison(candidate, incumbent, noise, Difference.level, "level within the margin")
        if candidate.games >= self.cap:
            return Comparison(candidate, incumbent, noise, Difference.level, "the cap")
        return None

    def nextBatch(self, played: int) -> int:
        return max(0, min(self.batch, self.cap - played))
