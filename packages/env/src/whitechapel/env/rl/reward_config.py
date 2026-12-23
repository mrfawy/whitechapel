from dataclasses import dataclass, replace

from whitechapel.core.option import option
from whitechapel.core.side import Side as AnySide
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.nights import LAST_NIGHT
from whitechapel.env.rl.side import Side


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and discounts (doc/rl-review.md R5); a weight of 0 switches
    a part off. Each is an option of the training command (core/config_options.py).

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
    # 0.1 was too weak to guide exploration (stage 0)
    jackDistance: float = option(default=1.0, helpText="weight of Jack's shaping by his distance to his hideout")
    # the police close in, and stand across Jack's way home: a night's shaping adds up to zero, so it guides their
    # moves without ever paying for a night, won or lost (fast3's distance shaping, at gamma 0.997, paid for lost
    # games; fast4's, which returned to 0 at each night's end, paid a bonus for every night played)
    policeDistance: float = option(
        default=0.25, helpText="weight of the police's shaping by the nearest officer's distance to Jack"
    )
    policeRoute: float = option(
        default=0.25, helpText="weight of the police's shaping by the nearest officer's distance to Jack's way home"
    )
    policeLocation: float = option(
        default=0.1, helpText="weight of the police's shaping by their belief at Jack's spot"
    )
    policeHideout: float = option(
        default=0.05, helpText="weight of the police's shaping by their belief at Jack's hideout"
    )
    # the formation shapers: off by default, measured in doc/stalled-learning.md ("formation potentials")
    policeBlock: float = option(
        default=0.0, helpText="weight of the police's shaping by whether the formation cuts Jack off from home"
    )
    policeIntercept: float = option(
        default=0.0, helpText="weight of the police's shaping by whether the formation can cut every way home first"
    )
    gammaJack: float = option(default=0.99, helpText="Jack's discount")
    # 1: the outcome counts in full from the police's first decision of a ~290-decision game (0.997 left 0.42 of it)
    gammaPolice: float = option(default=1.0, helpText="the police's discount")
    eps: float = option(default=1e-3, helpText="added to a belief before its log, in the belief shaping")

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

    def gamma(self, side: AnySide) -> float:
        return self.gammaJack if Side(side.value) == Side.jack else self.gammaPolice

    def withoutBelief(self) -> "RewardConfig":
        """The same rewards without the shaping that reads the police belief: for
        games played with the belief tracker off."""
        return replace(self, policeLocation=0.0, policeHideout=0.0)

    def forBelief(self, belief: BeliefSettings | None) -> "RewardConfig":
        """These rewards for games that track the belief this way: without the
        belief's shaping when none is tracked (nothing to shape with)."""
        return self if belief is not None else self.withoutBelief()
