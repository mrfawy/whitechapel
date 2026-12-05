from dataclasses import dataclass

from whitechapel.core.side import Side
from whitechapel.toy.toy_side import ToySide


@dataclass(frozen=True)
class ToyRewards:
    """The toy game's reward settings (core.reward_settings.RewardSettings):
    +-outcome at the end, the runner's potential-based shaping by its distance
    home (weight `runnerDistance`, 0: off), and each side's discount."""

    outcome: float = 1.0
    runnerDistance: float = 0.0
    gammaRunner: float = 0.99
    gammaChaser: float = 0.95

    def gamma(self, side: Side) -> float:
        return self.gammaRunner if ToySide(side.value) == ToySide.runner else self.gammaChaser
