from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from whitechapel.train.diagnostics.critic_game import CriticGame
from whitechapel.train.diagnostics.return_target import ReturnTarget
from whitechapel.train.imitation.recorded_game import Leaf, nestedRows


@dataclass(frozen=True)
class CriticDecisions:
    """The decisions of several of the critic probe's games in one: their
    observations' parts, their network's own critic's values, and their
    returns by target, one row per decision."""

    leaves: dict[Leaf, np.ndarray]
    values: np.ndarray
    returns: dict[ReturnTarget, np.ndarray]

    @classmethod
    def of(cls, games: Sequence[CriticGame]) -> "CriticDecisions":
        """The games' decisions, in their order; ValueError if they hold none."""
        played = [g for g in games if g.decisions]
        if not played:
            raise ValueError(f"no decision in {len(games)} games")
        leaves = {leaf: np.concatenate([g.leaves[leaf] for g in played]) for leaf in played[0].leaves}
        returns = {target: np.concatenate([g.returns[target] for g in played]) for target in ReturnTarget}
        return cls(leaves, np.concatenate([g.values for g in played]), returns)

    def __len__(self) -> int:
        return len(self.returns[ReturnTarget.everything])

    def observations(self, rows: np.ndarray) -> dict:
        """These rows' observations, a batch for the networks."""
        return nestedRows(self.leaves, rows)
