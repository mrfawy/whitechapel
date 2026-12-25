from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class OutcomeRewardOptions:
    """The whole game's reward keys of OutcomeRewards (core.reward_options.RewardOptions).
    None is a key left out: the default."""

    outcome: float | None = option(default=None, helpText="+- this to the winner and the loser at the end")
