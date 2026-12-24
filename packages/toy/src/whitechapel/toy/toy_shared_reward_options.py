from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class ToySharedRewardOptions:
    """The reward keys of the whole toy game (core.reward_options.RewardOptions).
    None is a key left out: the default (ToyRewards)."""

    outcome: float | None = option(default=None, helpText="+- this to the winner and the loser at the end")
