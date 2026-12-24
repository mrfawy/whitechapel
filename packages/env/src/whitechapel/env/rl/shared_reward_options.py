from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class SharedRewardOptions:
    """The reward keys of the whole game: a run config's top-level `[rewards]`
    table (core.reward_options.RewardOptions). None is a key left out: the
    default (RewardConfig)."""

    outcome: float | None = option(default=None, helpText="+- this to the winner and the loser at the end")
    nightOutcome: float | None = option(
        default=None,
        helpText="+ this to Jack and - to the police when a night ends with Jack home "
        "(the last night's is the game's outcome)",
    )
