from typing import Protocol

from game import Game
from rl.encoding import Encoding
from rl.side import Side


class GameView(Protocol):
    """What a policy reads of a game: the RL env (`WhitechapelEnv`), or a play
    session's `PolicyView` over its own game, so policies play the same in
    training and at the client."""

    @property
    def game(self) -> Game: ...

    @property
    def encoding(self) -> Encoding: ...

    def legalActions(self) -> list[int]:
        """The side to move's legal action indices."""
        ...

    def observe(self, side: Side, /) -> dict:
        """A side's observation and action mask."""
        ...
