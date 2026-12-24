from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from whitechapel.core.reward_fields import rewardsWith
from whitechapel.core.reward_options import SHAPER
from whitechapel.core.side import Side as AnySide
from whitechapel.env.components.track.nights import LAST_NIGHT
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.shared_reward_options import SharedRewardOptions
from whitechapel.env.rl.side import Side

# each side's keys (side_reward_options.py), by the field that holds the side's value
SIDE_FIELDS = {
    Side.jack: {SHAPER: "jackShaper", "gamma": "gammaJack"},
    Side.police: {SHAPER: "policeShaper", "gamma": "gammaPolice"},
}


@dataclass(frozen=True)
class RewardConfig:
    """The rewards (doc/rl-review.md R5): the outcomes, each side's shaper by
    name (env/rl/shaping/, registered by side) and the discounts. A run sets
    them by keys (`forSide`): the whole game's (shared_reward_options.py) and
    its side's (side_reward_options.py), whose defaults are these.

    A game totals its outcome and its nights' outcomes (the shaping adds up to
    zero over every night: core/turn_based_env.py), so the winner's total is
    positive and the loser's negative as long as the nights a loser can win
    (every night but the last) are worth less than the outcome: checked here."""

    outcome: float = 1.0  # +- this to the winner and the loser at the end
    # the game is played night by night: each night Jack gets home is an outcome of its own
    # (doc/stalled-learning.md), + to Jack and - to the police; the last night's is the game's outcome
    nightOutcome: float = 0.25
    jackShaper: str = "home"  # Jack's reward shaper, by name (none: no shaping)
    policeShaper: str = "pursuit"  # the police's
    gammaJack: float = 0.99  # Jack's discount
    # 1: the outcome counts in full from the police's first decision of a ~290-decision game (0.997 left 0.42 of it)
    gammaPolice: float = 1.0

    def __post_init__(self):
        if self.outcome <= 0 or self.nightOutcome < 0:
            raise ValueError(
                f"the outcome ({self.outcome}) must be positive and a night's ({self.nightOutcome}) not negative"
            )
        wonByLoser = LAST_NIGHT * self.nightOutcome  # every night but the last, which is the outcome
        if wonByLoser >= self.outcome:
            raise ValueError(
                f"{LAST_NIGHT} nights' outcomes ({wonByLoser}) must be worth less than the game's ({self.outcome}): "
                "a lost game would total zero or more for its loser"
            )
        for side in Side:
            SHAPERS.lookup(side, self.shaper(side))  # a name the side has no shaper for fails here, not in a run

    @classmethod
    def forSide(cls, side: AnySide, settings: Mapping[str, Any]) -> "RewardConfig":
        """The rewards of a run that trains `side`: the defaults, with the whole
        game's keys and the side's (shaper, gamma: its own fields) given in
        `settings`; ValueError for any other key."""
        shared = {f.name: f.name for f in fields(SharedRewardOptions)}
        return rewardsWith(cls(), side, settings, shared | SIDE_FIELDS[Side(side.value)])

    def gamma(self, side: AnySide) -> float:
        return self.gammaJack if Side(side.value) == Side.jack else self.gammaPolice

    def shaper(self, side: AnySide) -> str:
        """The name of the shaper of `side`'s rewards."""
        return self.jackShaper if Side(side.value) == Side.jack else self.policeShaper
