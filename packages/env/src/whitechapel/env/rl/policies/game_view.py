from typing import Protocol

from whitechapel.env.engine import Engine
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.side import Side


class GameView(Protocol):
    """What a policy reads of a game: the RL env (`WhitechapelEnv`), or a play
    session's `TurnView` over its own game (env/rl/turn_view.py, which the env
    reads through too), so policies play the same in training and at the client."""

    @property
    def game(self) -> Engine: ...

    @property
    def encoding(self) -> Encoding: ...

    def legalActions(self) -> list[int]:
        """The side to move's legal action indices."""
        ...

    def observe(self, side: Side, /) -> dict:
        """A side's observation and action mask."""
        ...
