from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.core.side import Side
from whitechapel.toy.toy_side import ToySide


@dataclass(frozen=True)
class ToyRewards:
    """The toy game's reward settings (core.reward_settings.RewardSettings):
    +-outcome at the end, the runner's potential-based shaping by its distance
    home (weight `runnerDistance`, 0: off), and each side's discount; each is
    an option of the training command (core/config_options.py)."""

    outcome: float = option(default=1.0, helpText="+- this to the winner and the loser at the end")
    runnerDistance: float = option(default=0.0, helpText="weight of the runner's shaping by its distance home")
    gammaRunner: float = option(default=0.99, helpText="the runner's discount")
    gammaChaser: float = option(default=0.95, helpText="the chaser's discount")

    def gamma(self, side: Side) -> float:
        return self.gammaRunner if ToySide(side.value) == ToySide.runner else self.gammaChaser
