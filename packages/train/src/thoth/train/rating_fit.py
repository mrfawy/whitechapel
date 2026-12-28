import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord

ELO = 400 / math.log(10)  # Elo's scale: 400 points for odds of ten to one
PRIOR_GAMES = 1.0  # each agent as if it had drawn this many games with the pinned one: an unbeaten one stays finite
STEPS = 100  # Newton's steps at most; the fit is convex, so it converges in a few
TOLERANCE = 1e-9  # a step this small: converged

Agent = TypeVar("Agent", bound=Hashable)
Record = tuple[Agent, Agent, WinRecord]  # a player, its opponent and the player's record against it


@dataclass(frozen=True)
class RatingFit(Generic[Agent]):
    """Every agent of a table of results rated from all its games at once:
    Bradley-Terry by maximum likelihood (the model Elo approximates), on Elo's
    scale, with its noise from the fit. `pinned` is held at 0, so the scale
    stays where it is as the table grows, and each agent counts a draw of
    PRIOR_GAMES against it, so one that never lost stays finite. The
    framework's one rating: the benchmark's and the league's."""

    pinned: Agent
    records: Sequence[Record[Agent]]

    def ratings(self) -> dict[Agent, Estimate]:
        """Each agent's rating with its variance, `pinned` at 0 (no records: the pinned one alone)."""
        agents = list(
            dict.fromkeys(
                [self.pinned, *(agent for player, opponent, _ in self.records for agent in (player, opponent))]
            )
        )
        values, variances = self._solved(agents)
        return {
            agent: Estimate(ELO * value, ELO * ELO * variance)
            for agent, value, variance in zip(agents, values, variances, strict=True)
        }

    def _solved(self, agents: list[Agent]) -> tuple[np.ndarray, np.ndarray]:
        """Each agent's rating and variance, in natural units (the pinned one's: 0, 0): Newton's method on the
        negative log-likelihood of every record, the prior games added."""
        ratings, variances = np.zeros(len(agents)), np.zeros(len(agents))
        if len(agents) == 1:
            return ratings, variances
        players, opponents, wins, games = self._pairs(agents)
        for _ in range(STEPS):
            gradient, hessian = _derivatives(ratings, players, opponents, wins, games)
            step = np.linalg.solve(hessian[1:, 1:], gradient[1:])
            ratings[1:] -= step
            if np.abs(step).max(initial=0.0) < TOLERANCE:
                break
        _, hessian = _derivatives(ratings, players, opponents, wins, games)
        variances[1:] = np.diag(np.linalg.inv(hessian[1:, 1:]))
        return ratings, variances

    def _pairs(self, agents: list[Agent]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every record's indices, wins and games, and each agent's prior games against the pinned one."""
        index = {agent: place for place, agent in enumerate(agents)}
        played = [(index[player], index[opponent], r.wins, r.games) for player, opponent, r in self.records]
        prior = [(place, 0, PRIOR_GAMES / 2, PRIOR_GAMES) for place in range(1, len(agents))]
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
