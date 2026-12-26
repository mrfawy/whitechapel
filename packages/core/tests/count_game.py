from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from thoth.core.episode_end import EpisodeEnd
from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv


class CountSide(str, Enum):
    first = "first"
    second = "second"

    @property
    def opponent(self) -> "CountSide":
        return CountSide.second if self == CountSide.first else CountSide.first


@dataclass(frozen=True)
class CountRewards:
    outcome: float = 1.0

    def gamma(self, side: Side) -> float:
        return 1.0


class CountGame(TurnBasedEnv[CountSide]):
    """The sides take turns adding 1 to a count, the first side winning at
    `END`. Reaching `HALF` is an event that pays the first side 0.5 (the second
    -0.5) and ends a stretch whose shaping counts on its own; the first side's
    potential is 0.1 times the count."""

    HALF, END = 2, 4

    def __init__(self):
        super().__init__((CountSide.first, CountSide.second), CountRewards())
        self.count = 0

    def newGame(self, seed: int) -> None:
        self.count = 0

    def sideToMove(self) -> CountSide:
        return CountSide.first if self.count % 2 == 0 else CountSide.second

    def legalActions(self) -> list[int]:
        return [0]

    def apply(self, action: int) -> None:
        self.count += 1

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        return (EpisodeEnd(CountSide.first), {}) if self.count == self.END else None

    def sideView(self, side: CountSide) -> int:
        return self.count

    def observation(self, side: CountSide) -> dict:
        return {"count": np.array([self.count], np.float32)}

    def mask(self, side: CountSide, legal: list[int]) -> np.ndarray:
        return np.array([1 if 0 in legal else 0], np.int8)

    def potential(self, side: CountSide) -> float:
        return 0.1 * self.count if side == CountSide.first else 0.0

    def eventRewards(self) -> dict[CountSide, float]:
        return {CountSide.first: 0.5, CountSide.second: -0.5} if self.count == self.HALF else {}

    def shapingRestarts(self) -> bool:
        return self.count == self.HALF
