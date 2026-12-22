from dataclasses import dataclass

import numpy as np

from whitechapel.train.diagnostics.return_target import ReturnTarget
from whitechapel.train.imitation.recorded_game import Leaf, stackedLeaves


@dataclass(frozen=True)
class CriticGame:
    """One game's decisions of the critic probe's network, made where the game
    was played (a worker process): its observations (each part stacked, one row
    per decision, as RecordedGame keeps them), its own critic's value of each
    (none when its critic can't be read), and the returns that followed each, by
    target."""

    leaves: dict[Leaf, np.ndarray]
    values: np.ndarray
    returns: dict[ReturnTarget, np.ndarray]

    @classmethod
    def of(
        cls, observations: list[dict], values: list[float], returns: dict[ReturnTarget, list[float]]
    ) -> "CriticGame":
        targets = {target: np.asarray(followed, np.float32) for target, followed in returns.items()}
        return cls(stackedLeaves(observations), np.asarray(values, np.float32), targets)

    @property
    def decisions(self) -> int:
        return len(self.returns[ReturnTarget.everything])
