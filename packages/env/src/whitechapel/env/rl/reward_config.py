from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.core.side import Side as AnySide
from whitechapel.env.components.track.nights import LAST_NIGHT
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@dataclass(frozen=True)
class RewardConfig:
    """The rewards (doc/rl-review.md R5): the outcomes, each side's shaper by
    name (env/rl/shaping/, registered by side) and the discounts. Each is an
    option of the training command (core/config_options.py).

    A game totals its outcome and its nights' outcomes (the shaping adds up to
    zero over every night: core/turn_based_env.py), so the winner's total is
    positive and the loser's negative as long as the nights a loser can win
    (every night but the last) are worth less than the outcome: checked here."""

    outcome: float = option(default=1.0, helpText="+- this to the winner and the loser at the end")
    # the game is played night by night: each night Jack gets home is an outcome of its own (doc/stalled-learning.md)
    nightOutcome: float = option(
        default=0.25,
        helpText="+ this to Jack and - to the police when a night ends with Jack home "
        "(the last night's is the game's outcome)",
    )
    jackShaper: str = option(default="home", helpText="Jack's reward shaper, by name (none: no shaping)")
    policeShaper: str = option(default="pursuit", helpText="the police's reward shaper, by name (none: no shaping)")
    gammaJack: float = option(default=0.99, helpText="Jack's discount")
    # 1: the outcome counts in full from the police's first decision of a ~290-decision game (0.997 left 0.42 of it)
    gammaPolice: float = option(default=1.0, helpText="the police's discount")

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

    def gamma(self, side: AnySide) -> float:
        return self.gammaJack if Side(side.value) == Side.jack else self.gammaPolice

    def shaper(self, side: AnySide) -> str:
        """The name of the shaper of `side`'s rewards."""
        return self.jackShaper if Side(side.value) == Side.jack else self.policeShaper
