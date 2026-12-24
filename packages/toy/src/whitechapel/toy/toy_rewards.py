from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from whitechapel.core.reward_fields import rewardsWith
from whitechapel.core.side import Side
from whitechapel.toy.toy_shared_reward_options import ToySharedRewardOptions
from whitechapel.toy.toy_side import ToySide

# each side's keys (toy_side_reward_options.py), by the field that holds the side's value: the chaser has no shaping
SIDE_FIELDS = {
    ToySide.runner: {"gamma": "gammaRunner", "distance": "runnerDistance"},
    ToySide.chaser: {"gamma": "gammaChaser"},
}


@dataclass(frozen=True)
class ToyRewards:
    """The toy game's reward settings (core.reward_settings.RewardSettings):
    +-outcome at the end, the runner's potential-based shaping by its distance
    home (weight `runnerDistance`, 0: off), and each side's discount. A run sets
    them by keys (`forSide`), whose defaults are these."""

    outcome: float = 1.0
    runnerDistance: float = 0.0
    gammaRunner: float = 0.99
    gammaChaser: float = 0.95

    @classmethod
    def forSide(cls, side: Side, settings: Mapping[str, Any]) -> "ToyRewards":
        """The rewards of a run that trains `side`: the defaults, with the game's
        keys and the side's given in `settings`; ValueError for any other key."""
        shared = {f.name: f.name for f in fields(ToySharedRewardOptions)}
        return rewardsWith(cls(), side, settings, shared | SIDE_FIELDS[ToySide(side.value)])

    def gamma(self, side: Side) -> float:
        return self.gammaRunner if ToySide(side.value) == ToySide.runner else self.gammaChaser
