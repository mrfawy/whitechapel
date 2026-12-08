from dataclasses import dataclass
from typing import Any

from whitechapel.env.commands.command import Command


@dataclass(frozen=True)
class PlayedCommand:
    """A command a session played (a move, or a night's setup), with the state of
    Python's `random` just before it. Replaying the commands in order, each from
    its own random state, rebuilds the game exactly as it was played: the engine
    draws a random setup from `random` when a night starts, and whatever else
    drew from `random` in between doesn't change those draws."""

    command: Command
    randomState: tuple[Any, ...]
