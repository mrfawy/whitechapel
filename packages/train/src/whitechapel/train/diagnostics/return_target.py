from enum import Enum


class ReturnTarget(Enum):
    """What a critic is asked to predict from one of a player's positions (the
    critic probe): each is a return that followed the decision there."""

    everything = "everything"
    outcome = "outcome"
    stretch = "stretch"

    @property
    def meaning(self) -> str:
        return MEANINGS[self]


MEANINGS = {
    ReturnTarget.everything: "every reward to the end, discounted as in training: outcome, events, shaping",
    ReturnTarget.outcome: "the outcome alone: +1 won, -1 lost, 0 drawn",
    ReturnTarget.stretch: "every reward to the end of the stretch of play (shapingRestarts) or of the game",
}
