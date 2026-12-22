import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from whitechapel.core.population import Population
from whitechapel.train.network_select.nash_mixes import moved, smoothed, strengths


@dataclass(frozen=True)
class RoundRecord:
    """The meta-game after a round (round 0: after the warm-up) between the
    candidates of the game's `populations`: each population's candidates (by
    population name), each candidate's checkpoint, the payoff matrix
    (`matrix[r][c]`, the first population's candidate r's win rate against its
    opponents' candidate c, over `games` games; payoff_matrix.py), each
    population's Nash mix (by population name), and the candidates dropped so
    far, by the round after which each was dropped.

    An asymmetric game's matrix is its first population against its second; a
    symmetric game's is its one population against itself, square, with one
    Nash mix (the rows').

    A dropped candidate's row or column keeps the rates of its last round, and
    its Nash share is 0 from then on: the mixes are those of the candidates
    still in play."""

    populations: tuple[Population, ...]  # the game's (populationsOf)
    round: int
    games: int
    candidates: dict[str, tuple[str, ...]]
    checkpoints: dict[str, str]
    matrix: tuple[tuple[float, ...], ...]
    mixes: dict[str, tuple[float, ...]]
    value: float  # the rows' win rate when both play their Nash mix
    dropped: dict[str, int]

    @property
    def rows(self) -> Population:
        return self.populations[0]

    @property
    def columns(self) -> Population:
        """The rows' opponents: the second population, or a symmetric game's one population itself."""
        return self.populations[-1]

    def ids(self, players: Population) -> tuple[str, ...]:
        return self.candidates[players.name]

    def inPlay(self, players: Population) -> tuple[str, ...]:
        """The population's candidates in this round's matrix (those dropped after it among them)."""
        return tuple(i for i in self.ids(players) if self.dropped.get(i, self.round) >= self.round)

    def alive(self, players: Population) -> tuple[str, ...]:
        """The population's candidates that go on to the next round."""
        return tuple(i for i in self.ids(players) if i not in self.dropped)

    def nash(self, players: Population) -> np.ndarray:
        return np.array(self.mixes[players.name])

    def opponentMix(self, players: Population, epsilon: float) -> np.ndarray:
        """The population's candidates as its opponents' opponents next round:
        its Nash mix over those still in, with `epsilon` of it spread evenly."""
        ids, alive = self.ids(players), self.alive(players)
        keep = np.array([i in alive for i in ids])
        nash = np.where(keep, self.nash(players), 0.0)
        nash = nash / nash.sum() if nash.sum() > 0 else keep / keep.sum()
        mix = np.zeros(len(ids))
        mix[keep] = smoothed(nash[keep], epsilon)
        return mix

    def strengths(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Each population's win rates against its opponents' Nash mix, and their margins, by population name."""
        return {players.name: self._strengthsOf(players) for players in self.populations}

    def behind(self, players: Population) -> set[str]:
        """The population's candidates in play this round that are clearly behind its
        best: their rate's interval (two standard errors) lies wholly under the best one's."""
        rates, margins = self.strengths()[players.name]
        ids, inPlay = self.ids(players), self.inPlay(players)
        playing = [k for k, i in enumerate(ids) if i in inPlay]
        best = max(playing, key=lambda k: rates[k])
        return {ids[k] for k in playing if rates[k] + margins[k] < rates[best] - margins[best]}

    def movedFrom(self, before: "RoundRecord") -> float:
        """How far the Nash mixes moved since `before`: the largest of the populations'."""
        return max(moved(before.nash(players), self.nash(players)) for players in self.populations)

    def _strengthsOf(self, players: Population) -> tuple[np.ndarray, np.ndarray]:
        """The rows' rates are the matrix's against the columns' mix; the
        columns' are the rest of it, against the rows' mix."""
        wins, variance = np.array(self.matrix), self._variance()
        if players == self.rows:
            return strengths(wins, self.nash(self.columns), variance)
        return strengths((1.0 - wins).T, self.nash(self.rows), variance.T)

    def _variance(self) -> np.ndarray:
        """Each cell's variance over its games; a symmetric matrix's diagonal,
        a candidate against itself, is known without a game."""
        wins = np.array(self.matrix)
        variance = wins * (1.0 - wins) / self.games
        if self.rows == self.columns:
            np.fill_diagonal(variance, 0.0)
        return variance

    def save(self, path: Path) -> None:
        saved = {
            "round": self.round,
            "games": self.games,
            "candidates": {name: list(ids) for name, ids in self.candidates.items()},
            "checkpoints": self.checkpoints,
            "matrix": [list(row) for row in self.matrix],
            "mixes": {name: list(mix) for name, mix in self.mixes.items()},
            "value": self.value,
            "dropped": self.dropped,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path, populations: tuple[Population, ...]) -> "RoundRecord":
        """A saved round between the candidates of `populations` (the game's)."""
        saved = json.loads(path.read_text())
        return cls(
            populations=populations,
            round=saved["round"],
            games=saved["games"],
            candidates={name: tuple(ids) for name, ids in saved["candidates"].items()},
            checkpoints=saved["checkpoints"],
            matrix=tuple(tuple(row) for row in saved["matrix"]),
            mixes={name: tuple(mix) for name, mix in saved["mixes"].items()},
            value=saved["value"],
            dropped=saved["dropped"],
        )
