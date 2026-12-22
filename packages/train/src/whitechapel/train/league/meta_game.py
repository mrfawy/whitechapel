from dataclasses import dataclass

import numpy as np

from whitechapel.train import nash
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Match, Player

SELF = 0.5  # a player's share against itself: the diagonal of a symmetric table


@dataclass
class MetaGame:
    """The table of results between the first population's players (`rows`) and
    their opponents' (`columns`): `wins[r, c]` is the share of games `rows[r]`
    won against `columns[c]`, over all their matches and seats (PSRO's empirical
    meta-game, doc/rl-review.md R6.3). An asymmetric game's table is the first
    population against the second; a symmetric game's is its one population
    against itself, square, a player against itself one half. A player's
    population is on its record, so the table needs no game."""

    rows: list[Player]
    columns: list[Player]
    wins: np.ndarray

    @property
    def symmetric(self) -> bool:
        """Whether the rows and the columns are the same players (one population)."""
        return [p.id for p in self.rows] == [p.id for p in self.columns]

    @staticmethod
    def isComplete(rows: list[Player], columns: list[Player], matches: list[Match]) -> bool:
        """Whether every pair of these players has played (a table can be made)."""
        totals = MatchTotals(matches)
        return all(row.id == column.id or totals.record(row.id, column.id).games for row in rows for column in columns)

    @classmethod
    def of(cls, rows: list[Player], columns: list[Player], matches: list[Match]) -> "MetaGame":
        """The table for these players; every pair must have played (isComplete)."""
        totals = MatchTotals(matches)
        wins = np.zeros((len(rows), len(columns)))
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                wins[r, c] = SELF if row.id == column.id else cls._rate(totals, row, column)
        return cls(rows, columns, wins)

    @staticmethod
    def _rate(totals: MatchTotals, player: Player, opponent: Player) -> float:
        record = totals.record(player.id, opponent.id)
        if record.games == 0:
            raise ValueError(f"{player.name} and {opponent.name} haven't played")
        return record.rate

    def solve(self) -> Equilibrium:
        """The equilibrium, keyed by the players' population names: a table to
        solve has players on both sides. A symmetric table's one mix is its rows' mix."""
        if not self.rows or not self.columns:
            raise ValueError("an equilibrium needs players on both sides")
        rowMix, columnMix, value = nash.solve(self.wins)
        rowRatings = self.wins @ columnMix  # each row player's win rate against the columns' mix
        rows = self.rows[0].population
        if self.symmetric:
            return Equilibrium(
                weights={rows: self._byId(self.rows, rowMix)},
                ratings={rows: self._byId(self.rows, self.wins @ rowMix)},
                value=value,
            )
        columnRatings = 1.0 - rowMix @ self.wins  # each column player's win rate against the rows' mix
        columns = self.columns[0].population
        return Equilibrium(
            weights={rows: self._byId(self.rows, rowMix), columns: self._byId(self.columns, columnMix)},
            ratings={rows: self._byId(self.rows, rowRatings), columns: self._byId(self.columns, columnRatings)},
            value=value,
        )

    def winRate(self, player: Player, opponent: Player) -> float:
        """`player`'s share of the games won against `opponent`, from every seat."""
        if any(p.id == player.id for p in self.rows) and any(p.id == opponent.id for p in self.columns):
            return float(self.wins[self._index(self.rows, player), self._index(self.columns, opponent)])
        return 1.0 - float(self.wins[self._index(self.rows, opponent), self._index(self.columns, player)])

    def payoff(self, player: Player, mix: dict[int, float]) -> float:
        """`player`'s win rate against its opponents' members of `mix` (weights by
        player id), each counted by its share."""
        opponents = [o for o in self.opponents(player) if inMix(mix.get(o.id, 0.0))]
        total = sum(mix[o.id] for o in opponents)
        return sum(mix[o.id] * self.winRate(player, o) for o in opponents) / total

    def gain(self, player: Player, mix: dict[int, float]) -> float:
        """How much more `player` wins against its opponents' part of `mix` than
        its own population's part does. For a new best response to a Nash mix,
        PSRO's estimate of how exploitable that mix was: about 0 once the league
        has converged, and never more than a true best response gains."""
        own = [p for p in self.teammates(player) if inMix(mix.get(p.id, 0.0))]
        value = sum(mix[p.id] * self.payoff(p, mix) for p in own) / sum(mix[p.id] for p in own)
        return self.payoff(player, mix) - value

    def worstCase(self, player: Player) -> float:
        """`player`'s lowest win rate against any of its opponents but itself (a
        symmetric table's lone player has only itself: one half)."""
        return min((self.winRate(player, o) for o in self.opponents(player) if o.id != player.id), default=SELF)

    def opponents(self, player: Player) -> list[Player]:
        """Its opponents' players in the table: the columns for a row player (in a
        symmetric table, its own population), the rows for a column player."""
        return self.columns if any(p.id == player.id for p in self.rows) else self.rows

    def teammates(self, player: Player) -> list[Player]:
        """The players of its own population in the table."""
        return self.rows if any(p.id == player.id for p in self.rows) else self.columns

    @staticmethod
    def _index(players: list[Player], player: Player) -> int:
        return next(i for i, p in enumerate(players) if p.id == player.id)

    @staticmethod
    def _byId(players: list[Player], values: np.ndarray) -> dict[int, float]:
        return {p.id: float(v) for p, v in zip(players, values, strict=False)}
