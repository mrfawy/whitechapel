from dataclasses import Field
from typing import Any, ClassVar, Protocol

from whitechapel.core.side import Side


class RewardSettings(Protocol):
    """A game's reward settings (weights and discounts): a frozen dataclass the
    game makes (`Game.defaultRewards`), whose tunable fields are options
    (core/option.py). The trainer records them with a run and asks each side's
    discount; the game's environment reads the rest."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]  # a dataclass: its options are its fields

    @property
    def outcome(self) -> float:
        """+- this to the winner and the loser at the end of an episode."""
        ...

    def gamma(self, side: Side) -> float:
        """The side's discount, for its returns."""
        ...
