from dataclasses import dataclass

import numpy as np

from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.result_table import ResultTable

PRIOR_GAMES = 1.0  # each agent as if it had drawn this many games with the pinned one: an unbeaten one stays finite
STEPS = 100  # Newton's steps at most; the fit is convex, so it converges in a few
TOLERANCE = 1e-9  # a step this small: converged


@dataclass(frozen=True)
class RatingFit:
    """A benchmark's ratings fitted (ratings.py), in natural units: Newton's method on the negative log-likelihood of
    every pair's record, the prior games against the first agent (the
    pinned one) added, its rating held at 0."""

    agents: list[Contestant]
    table: ResultTable

    def solved(self) -> tuple[np.ndarray, np.ndarray]:
        """Each agent's rating and variance, in natural units (the pinned one's: 0, 0)."""
        ratings, variances = np.zeros(len(self.agents)), np.zeros(len(self.agents))
        if len(self.agents) == 1:
            return ratings, variances
        players, opponents, wins, games = self.pairs()
        for _ in range(STEPS):
            gradient, hessian = _derivatives(ratings, players, opponents, wins, games)
            step = np.linalg.solve(hessian[1:, 1:], gradient[1:])
            ratings[1:] -= step
            if np.abs(step).max(initial=0.0) < TOLERANCE:
                break
        _, hessian = _derivatives(ratings, players, opponents, wins, games)
        variances[1:] = np.diag(np.linalg.inv(hessian[1:, 1:]))
        return ratings, variances

    def pairs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every played pair's indices, wins and games, and each agent's prior games against the pinned one."""
        index = {agent: place for place, agent in enumerate(self.agents)}
        played = [(index[player], index[opponent], r.wins, r.games) for (player, opponent), r in self.table.pairs()]
        prior = [(place, 0, PRIOR_GAMES / 2, PRIOR_GAMES) for place in range(1, len(self.agents))]
        rows = played + prior
        players, opponents, wins, games = (np.array([row[k] for row in rows], dtype=float) for k in range(4))
        return players.astype(int), opponents.astype(int), wins, games


def _derivatives(
    ratings: np.ndarray, players: np.ndarray, opponents: np.ndarray, wins: np.ndarray, games: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The negative log-likelihood's gradient and Hessian at `ratings`."""
    expected = games / (1 + np.exp(ratings[opponents] - ratings[players]))
    surprise = expected - wins
    gradient = np.zeros(len(ratings))
    np.add.at(gradient, players, surprise)
    np.add.at(gradient, opponents, -surprise)
    curvature = expected * (1 - expected / np.where(games > 0, games, 1))
    hessian = np.zeros((len(ratings), len(ratings)))
    np.add.at(hessian, (players, players), curvature)
    np.add.at(hessian, (opponents, opponents), curvature)
    np.add.at(hessian, (players, opponents), -curvature)
    np.add.at(hessian, (opponents, players), -curvature)
    return gradient, hessian
