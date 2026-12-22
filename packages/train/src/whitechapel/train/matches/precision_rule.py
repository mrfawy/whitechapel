from collections.abc import Sequence
from dataclasses import dataclass

from whitechapel.train.matches.cell_records import CellRecords
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.difference import Difference
from whitechapel.train.win_record import WinRecord

PRECISE, CAPPED = "precise enough", "the cap"  # why it stopped


@dataclass(frozen=True)
class PrecisionRule:
    """One player's win rate, played `batch` games at a time until its noise is
    at most `precision`, or `cap` games. The noise is about two standard
    errors, counted opponent by opponent (CellRecords.noise), each from its
    interval (Wilson's, WinRecord.noise), which stays sound at 0% and 100%,
    where plain standard errors would claim no noise after one lopsided batch.
    A lopsided pair is precise after few games, an even one needs the most: at a precision of 0.13, 30 games for 90% (or
    10%), 40 for 80%, 60 for 50%."""

    batch: int
    precision: float
    cap: int

    def __post_init__(self):
        if self.batch < 1 or self.cap < 1:
            raise ValueError(f"a batch of {self.batch} and a cap of {self.cap}: each at least one game")

    def judged(self, records: Sequence[CellRecords]) -> Comparison | None:
        if len(records) != 1:
            raise ValueError(f"the precision rule measures one player, not {len(records)}")
        record = records[0].total
        if not record.games:
            return None
        noise = records[0].noise()
        if noise <= self.precision:
            return Comparison(record, None, noise, Difference.level, PRECISE)
        if record.games >= self.cap:
            return Comparison(record, None, noise, Difference.level, CAPPED)
        return None

    def nextBatch(self, played: int) -> int:
        return max(0, min(self.batch, self.cap - played))

    def more(self, record: WinRecord) -> int:
        """The games to add to `record` next: 0 once it says enough."""
        return 0 if self.judged((CellRecords((record,)),)) is not None else self.nextBatch(record.games)
