from typing import Protocol

from whitechapel.train.matches.cell_job import CellJob
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.win_record import WinRecord


class CellBook(Protocol):
    """Where SharedGames' games are played and kept: in memory (KeptGames), or
    as the league's matches (train/league/pool_games.py)."""

    def record(self, player: str, cell: GameCell, /) -> WinRecord:
        """The player's games and wins in the cell so far."""
        ...

    def play(self, jobs: list[CellJob], /) -> None:
        """Play the jobs and keep their results."""
        ...
