from dataclasses import dataclass

import numpy as np

from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Match, Player


@dataclass
class PayoffTable:
    """The table of results between the two populations: `wins[r, c]` is the
    share of games that the first side's player `rows[r]` won against the
    second side's `columns[c]`, over all their matches, a draw counting half;
    NaN for a pair that hasn't met (the table fills with the games training
    plays, so many pairs never do). A player's side is the list that holds
    it, so the table needs no game. In a symmetric game the rows and the
    columns are the one population, each player's record against another
    from either seat, and against itself an even game."""

    rows: list[Player]
    columns: list[Player]
    wins: np.ndarray

    @classmethod
    def of(cls, rows: list[Player], columns: list[Player], matches: list[Match]) -> "PayoffTable":
        """The table for these players."""
        totals = MatchTotals(matches)
        wins = np.full((len(rows), len(columns)), np.nan)
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                rate = totals.rate(row.id, column.id)
                if rate is not None:
                    wins[r, c] = rate
        return cls(rows, columns, wins)
