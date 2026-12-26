from typing import Any, Protocol, TypeVar

from thoth.core.side import Side

SideT = TypeVar("SideT", bound=Side, contravariant=True)  # the game's own sides


class ViewedGame(Protocol[SideT]):
    """A game as a trained player reads it: each side's view, whose turn it is,
    and the legal actions (in the game's numbering). The game's environment
    (core/turn_based_env.py) is one, and so is any place a game is played from
    (Whitechapel's play sessions)."""

    def sideView(self, side: SideT) -> Any:
        """What `side` may know of the game now, under its rules."""
        ...

    def isToMove(self, side: SideT) -> bool:
        """Whether `side` decides now."""
        ...

    def legalActions(self) -> list[int]:
        """The legal actions of the side to move."""
        ...
