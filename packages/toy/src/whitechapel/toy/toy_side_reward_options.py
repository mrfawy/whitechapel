from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class ToySideRewardOptions:
    """The reward keys each toy side has its own value of, named without the
    side (core.reward_options.RewardOptions): its discount, and the weight of
    its shaping by its distance home, which only the runner has. None is a key
    left out: the side's default (ToyRewards)."""

    gamma: float | None = option(default=None, helpText="{side}'s discount (left out: the side's default)")
    distance: float | None = option(
        default=None, helpText="weight of {side}'s shaping by its distance home (the runner's only; 0: off)"
    )
