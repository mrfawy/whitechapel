from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from thoth.core.outcome_reward_options import OutcomeRewardOptions
from thoth.core.outcome_side_reward_options import OutcomeSideRewardOptions
from thoth.core.reward_fields import rewardsWith
from thoth.core.reward_options import RewardOptions
from thoth.core.side import Side

GAMMA = "gamma"  # the side key of the discount (outcome_side_reward_options.py)


@dataclass(frozen=True)
class OutcomeRewards:
    """The reward settings (core.reward_settings.RewardSettings) of a game
    rewarded by its outcome alone: +-`outcome` to the winner and the loser at
    the end, 0 to both after a draw, and one `discount` for every side, as a
    symmetric game's one player has (Connect Four's). A run sets them by keys
    (`forSide`): `[rewards] outcome`, `[<side>.rewards] gamma`."""

    outcome: float = 1.0
    discount: float = 0.99

    @classmethod
    def options(cls) -> RewardOptions:
        """Its keys as a run config's options (`Game.rewardOptions`)."""
        return RewardOptions(shared=OutcomeRewardOptions, side=OutcomeSideRewardOptions)

    @classmethod
    def forSide(cls, side: Side, settings: Mapping[str, Any]) -> "OutcomeRewards":
        """The rewards of a run that trains `side`: the defaults, with the keys
        given in `settings` (`Game.rewardsFor`); ValueError for any other key."""
        shared = {f.name: f.name for f in fields(OutcomeRewardOptions)}
        return rewardsWith(cls(), side, settings, shared | {GAMMA: "discount"})

    def gamma(self, side: Side) -> float:
        return self.discount
