from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class ToySideRewardOptions:
    """The reward keys each toy side has its own value of, named without the
    side (core.reward_options.RewardOptions): its discount, and its shaper by
    name (the runner's none or home, the chaser's none or pursuit). None is a
    key left out: the side's default (ToyRewards)."""

    gamma: float | None = option(default=None, helpText="{side}'s discount (left out: the side's default)")
    shaper: str | None = option(
        default=None, helpText="{side}'s reward shaper, by name (none: no shaping; left out: the side's default)"
    )
