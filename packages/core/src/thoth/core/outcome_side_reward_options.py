from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class OutcomeSideRewardOptions:
    """The side's reward keys of OutcomeRewards, named without the side
    (core.reward_options.RewardOptions): its discount. None is a key left
    out: the default."""

    gamma: float | None = option(default=None, helpText="{side}'s discount (left out: the default)")
