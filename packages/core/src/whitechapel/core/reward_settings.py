from typing import Protocol

from whitechapel.core.side import Side


class RewardSettings(Protocol):
    """A game's reward settings (weights and discounts), made by the game
    (`Game.rewardsFrom`). The trainer records them with a run and asks each
    side's discount; the game's environment reads the rest."""

    def gamma(self, side: Side) -> float:
        """The side's discount, for its returns."""
        ...
