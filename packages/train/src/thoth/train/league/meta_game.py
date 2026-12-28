from dataclasses import dataclass

import numpy as np

from thoth.train.league.match_totals import EVEN, MatchTotals
from thoth.train.league.models import Match, Player


@dataclass
class MetaGame:
    """The table of results between the two populations: `wins[r, c]` is the
    share of games that the first side's player `rows[r]` won against the
    second side's `columns[c]`, over all their matches (the payoff table), a
    draw counting half. A player's side is the list that holds it, so the
    table needs no game. In a symmetric game the rows and the
    columns are the one population, each player's record against another
    from either seat, and against itself an even game (EVEN)."""

    rows: list[Player]
    columns: list[Player]
    wins: np.ndarray

    @staticmethod
    def isComplete(rows: list[Player], columns: list[Player], matches: list[Match]) -> bool:
        """Whether every pair of these players has played (a table can be made)."""
        totals = MatchTotals(matches)
        return all(totals.rate(row.id, column.id) is not None for row in rows for column in columns)

    @classmethod
    def of(cls, rows: list[Player], columns: list[Player], matches: list[Match]) -> "MetaGame":
        """The table for these players; every pair must have played (isComplete)."""
        totals = MatchTotals(matches)
        wins = np.zeros((len(rows), len(columns)))
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                rate = totals.rate(row.id, column.id)
                if rate is None:
                    raise ValueError(f"{row.name} and {column.name} haven't played")
                wins[r, c] = rate
        return cls(rows, columns, wins)

    def winRate(self, player: Player, opponent: Player) -> float:
        """`player`'s share of the games won against `opponent`, whichever side it plays."""
        if self.isRow(player):
            return float(self.wins[self._index(self.rows, player), self._index(self.columns, opponent)])
        return 1.0 - float(self.wins[self._index(self.rows, opponent), self._index(self.columns, player)])

    def worstCase(self, player: Player) -> float:
        """`player`'s lowest win rate against any other member of the other side's
        population (a symmetric game's player alone in its population: its even
        game against itself)."""
        return min((self.winRate(player, o) for o in self.opponents(player) if o.id != player.id), default=EVEN)

    def opponents(self, player: Player) -> list[Player]:
        """The other side's players in the table (a symmetric game's: its whole population, itself among them)."""
        return self.columns if self.isRow(player) else self.rows

    def isRow(self, player: Player) -> bool:
        """Whether `player` is one of the rows (plays the game's first side)."""
        return any(p.id == player.id for p in self.rows)

    @staticmethod
    def _index(players: list[Player], player: Player) -> int:
        return next(i for i, p in enumerate(players) if p.id == player.id)
