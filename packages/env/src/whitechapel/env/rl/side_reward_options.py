from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class SideRewardOptions:
    """The reward keys each side has its own value of, named without the side: a
    run config's `[jack.rewards]` and `[police.rewards]` tables (core.reward_options.
    RewardOptions). None is a key left out: the side's default (RewardConfig)."""

    shaper: str | None = option(
        default=None, helpText="{side}'s reward shaper, by name (none: no shaping; left out: the side's default)"
    )
    gamma: float | None = option(default=None, helpText="{side}'s discount (left out: the side's default)")
