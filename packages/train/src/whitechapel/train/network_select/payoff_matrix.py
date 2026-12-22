from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from whitechapel.core.game import Game
from whitechapel.core.population import populationsOf
from whitechapel.train import nash
from whitechapel.train.matches.match_job import seated, seatings, shareOf
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.pairing import Pairing

SELF_RATE = 0.5  # a candidate against itself, in a symmetric game: even, without a game played


@dataclass(frozen=True)
class PayoffMatrix:
    """The layout of a network selection's payoff matrix: the game's first
    population's candidates (`rows`, by id) against its opponents' (`columns`),
    `games` games a cell, and how each cell is played.

    An asymmetric game's matrix is its first population against its second,
    each pair played from the seats their populations play. A symmetric game's
    is its one population against itself, square: a candidate against itself
    is SELF_RATE without playing, and each pair plays once, from both seats on
    the same seeds, its games split between them (train/matches/match_job.py),
    so the first move's advantage cancels; the cell below the diagonal is the
    rest of the one above it."""

    game: Game
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    games: int

    @classmethod
    def of(cls, game: Game, config: NetworkSelectConfig) -> "PayoffMatrix":
        mine = populationsOf(game)[0]
        rows, columns = (tuple(c.id for c in config.of(players)) for players in (mine, mine.opponents(game)))
        return cls(game, rows, columns, config.games)

    def empty(self) -> np.ndarray:
        """A matrix before any game: a symmetric one's diagonal already known."""
        wins = np.zeros((len(self.rows), len(self.columns)))
        if self.game.symmetric:
            np.fill_diagonal(wins, SELF_RATE)
        return wins

    def cells(self) -> list[tuple[int, int]]:
        """The cells played, each pair once: every one in an asymmetric game,
        those above the diagonal in a symmetric one."""
        if self.game.symmetric:
            return list(combinations(range(len(self.rows)), 2))
        return list(product(range(len(self.rows)), range(len(self.columns))))

    def pairings(self, r: int, c: int) -> tuple[Pairing, ...]:
        """The cell's matches, one per seating of its pair."""
        ways = seatings(self.game, populationsOf(self.game)[0])
        return tuple(
            Pairing(*seated(self.rows[r], self.columns[c], mineFirst=first), shareOf(self.games, len(ways), i), first)
            for i, first in enumerate(ways)
        )

    def fill(self, wins: np.ndarray, cell: tuple[int, int], played: dict[str, float]) -> None:
        """The cell's rate into `wins`, from its pairings' first seats' rates
        (`played`, by pairing name), and in a symmetric game its mirror cell."""
        r, c = cell
        wins[r, c] = sum(pairing.rowWins(played[pairing.name]) for pairing in self.pairings(r, c)) / self.games
        if self.game.symmetric:
            wins[c, r] = 1.0 - wins[r, c]

    def mixes(self, wins: np.ndarray, dropped: dict[str, int]) -> tuple[dict[str, tuple[float, ...]], float]:
        """Each population's Nash mix over its candidates still in (0 for those
        dropped), by population name, and the game's value (the rows' win rate).
        A symmetric game's one mix is its rows'."""
        rowsIn = [r for r, name in enumerate(self.rows) if name not in dropped]
        columnsIn = [c for c, name in enumerate(self.columns) if name not in dropped]
        rowMix, columnMix, value = nash.solve(wins[np.ix_(rowsIn, columnsIn)])
        mine = populationsOf(self.game)[0]
        mixes = {mine.name: _spread(rowMix, rowsIn, len(self.rows))}
        if not self.game.symmetric:
            mixes[mine.opponents(self.game).name] = _spread(columnMix, columnsIn, len(self.columns))
        return mixes, value


def _spread(mix: np.ndarray, kept: list[int], size: int) -> tuple[float, ...]:
    """A mix over the candidates `kept` as one over all `size` of them, 0 for the others."""
    whole = np.zeros(size)
    whole[kept] = mix
    return tuple(whole.tolist())
