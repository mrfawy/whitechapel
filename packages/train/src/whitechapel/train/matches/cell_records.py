import math
from dataclasses import dataclass

from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class CellRecords:
    """A player's records in each cell of shared games (an opponent from a
    seating; matches/shared_games.py), in the cells' order."""

    cells: tuple[WinRecord, ...]

    @property
    def total(self) -> WinRecord:
        return sum(self.cells, WinRecord(0, 0))

    def noise(self) -> float:
        """About two standard errors of the total rate, counted cell by cell:
        each cell's own interval (WinRecord.noise), weighted by its share of the
        games. An opponent the player nearly always beats, or nearly never,
        adds little noise; pooling every cell into one rate would count the
        difference between opponents as noise, and overstate it."""
        games = self.total.games
        if not games:
            return WinRecord(0, 0).noise()
        return math.sqrt(sum((c.games * c.noise() / games) ** 2 for c in self.cells if c.games))
