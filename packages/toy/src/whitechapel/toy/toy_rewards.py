from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from whitechapel.core.reward_fields import rewardsWith
from whitechapel.core.reward_options import SHAPER
from whitechapel.core.side import Side
from whitechapel.toy.toy_shared_reward_options import ToySharedRewardOptions
from whitechapel.toy.toy_side import ToySide

NO_SHAPING = "none"
HOME = "home"  # the runner's: its distance home
PURSUIT = "pursuit"  # the chaser's: its distance to the runner
SHAPERS = {ToySide.runner: (NO_SHAPING, HOME), ToySide.chaser: (NO_SHAPING, PURSUIT)}  # each side's, by name

# each side's keys (toy_side_reward_options.py), by the field that holds the side's value
SIDE_FIELDS = {
    ToySide.runner: {"gamma": "gammaRunner", SHAPER: "runnerShaper"},
    ToySide.chaser: {"gamma": "gammaChaser", SHAPER: "chaserShaper"},
}


@dataclass(frozen=True)
class ToyRewards:
    """The toy game's reward settings (core.reward_settings.RewardSettings):
    +-outcome at the end, each side's potential-based shaping by name (`none`;
    the runner's `home`, by its distance home; the chaser's `pursuit`, by its
    distance to the runner), and each side's discount. A run sets them by keys
    (`forSide`), whose defaults are these: no shaping."""

    outcome: float = 1.0
    runnerShaper: str = NO_SHAPING
    chaserShaper: str = NO_SHAPING
    gammaRunner: float = 0.99
    gammaChaser: float = 0.95

    def __post_init__(self):
        for side in ToySide:
            if self.shaper(side) not in SHAPERS[side]:
                raise ValueError(
                    f"the {side.value} has no shaper {self.shaper(side)!r}: its shapers are " + ", ".join(SHAPERS[side])
                )

    @classmethod
    def forSide(cls, side: Side, settings: Mapping[str, Any]) -> "ToyRewards":
        """The rewards of a run that trains `side`: the defaults, with the game's
        keys and the side's given in `settings`; ValueError for any other key."""
        shared = {f.name: f.name for f in fields(ToySharedRewardOptions)}
        return rewardsWith(cls(), side, settings, shared | SIDE_FIELDS[ToySide(side.value)])

    def gamma(self, side: Side) -> float:
        return self.gammaRunner if ToySide(side.value) == ToySide.runner else self.gammaChaser

    def shaper(self, side: Side) -> str:
        """The name of the shaper of `side`'s rewards."""
        return self.runnerShaper if ToySide(side.value) == ToySide.runner else self.chaserShaper
