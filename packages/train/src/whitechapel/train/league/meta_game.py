from dataclasses import dataclass

import numpy as np

from whitechapel.train.league import nash
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Match, Player


@dataclass
class MetaGame:
    """The table of results between the two populations: `wins[r, c]` is the
    share of games that the first side's player `rows[r]` won against the
    second side's `columns[c]`, over all their matches (PSRO's empirical
    meta-game, doc/rl-review.md R6.3). A player's side is the list that holds
    it, so the table needs no game."""

    rows: list[Player]
    columns: list[Player]
    wins: np.ndarray

    @staticmethod
    def isComplete(rows: list[Player], columns: list[Player], matches: list[Match]) -> bool:
        """Whether every pair of these players has played (a table can be made)."""
        played = {(m.firstId, m.secondId) for m in matches if m.games}
        return all((row.id, column.id) in played for row in rows for column in columns)

    @classmethod
    def of(cls, rows: list[Player], columns: list[Player], matches: list[Match]) -> "MetaGame":
        """The table for these players; every pair must have played (isComplete)."""
        played: dict[tuple[int, int], list[int]] = {}
        for m in matches:
            games, won = played.get((m.firstId, m.secondId), [0, 0])
            played[(m.firstId, m.secondId)] = [games + m.games, won + m.firstWins]
        wins = np.zeros((len(rows), len(columns)))
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                games, won = played.get((row.id, column.id), [0, 0])
                if games == 0:
                    raise ValueError(f"{row.name} and {column.name} haven't played")
                wins[r, c] = won / games
        return cls(rows, columns, wins)

    def solve(self) -> Equilibrium:
        """The equilibrium, keyed by the players' side values: a table to solve
        has players on both sides."""
        if not self.rows or not self.columns:
            raise ValueError("an equilibrium needs players on both sides")
        rowMix, columnMix, value = nash.solve(self.wins)
        rowRatings = self.wins @ columnMix  # each row player's win rate against the columns' mix
        columnRatings = 1.0 - rowMix @ self.wins  # each column player's win rate against the rows' mix
        rowSide, columnSide = self.rows[0].side, self.columns[0].side
        return Equilibrium(
            weights={rowSide: self._byId(self.rows, rowMix), columnSide: self._byId(self.columns, columnMix)},
            ratings={rowSide: self._byId(self.rows, rowRatings), columnSide: self._byId(self.columns, columnRatings)},
            value=value,
        )

    def winRate(self, player: Player, opponent: Player) -> float:
        """`player`'s share of the games won against `opponent`, whichever side it plays."""
        if self.isRow(player):
            return float(self.wins[self._index(self.rows, player), self._index(self.columns, opponent)])
        return 1.0 - float(self.wins[self._index(self.rows, opponent), self._index(self.columns, player)])

    def payoff(self, player: Player, mix: dict[int, float]) -> float:
        """`player`'s win rate against the other side's members of `mix` (weights
        by player id), each counted by its share."""
        opponents = [o for o in self.opponents(player) if inMix(mix.get(o.id, 0.0))]
        total = sum(mix[o.id] for o in opponents)
        return sum(mix[o.id] * self.winRate(player, o) for o in opponents) / total

    def gain(self, player: Player, mix: dict[int, float]) -> float:
        """How much more `player` wins against the other side's part of `mix`
        than its own side's part does. For a new best response to a Nash mix,
        PSRO's estimate of how exploitable that mix was: about 0 once the
        league has converged, and never more than a true best response gains."""
        own = [p for p in (self.rows if self.isRow(player) else self.columns) if inMix(mix.get(p.id, 0.0))]
        value = sum(mix[p.id] * self.payoff(p, mix) for p in own) / sum(mix[p.id] for p in own)
        return self.payoff(player, mix) - value

    def worstCase(self, player: Player) -> float:
        """`player`'s lowest win rate against any member of the other side."""
        return min(self.winRate(player, o) for o in self.opponents(player))

    def opponents(self, player: Player) -> list[Player]:
        """The other side's players in the table."""
        return self.columns if self.isRow(player) else self.rows

    def isRow(self, player: Player) -> bool:
        """Whether `player` is one of the rows (plays the game's first side)."""
        return any(p.id == player.id for p in self.rows)

    @staticmethod
    def _index(players: list[Player], player: Player) -> int:
        return next(i for i, p in enumerate(players) if p.id == player.id)

    @staticmethod
    def _byId(players: list[Player], values: np.ndarray) -> dict[int, float]:
        return {p.id: float(v) for p, v in zip(players, values, strict=False)}
