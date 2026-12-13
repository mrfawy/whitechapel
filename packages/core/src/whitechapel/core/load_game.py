"""Games by name: a game class registers itself under its `name`
(`@registerGame` on the class), and a command names it (--game, a config
file's `game` key). The game's package is a plugin (core/plugins.py)."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.game import Game
from whitechapel.core.registry import Registry

GAMES: Registry[str, Callable[[], Game]] = Registry("game")

GameClass = TypeVar("GameClass", bound=type)


def registerGame(cls: GameClass) -> GameClass:
    """A class decorator: the game is registered under its `name` (and made with no arguments)."""
    GAMES.register(cls.name)(cls)
    return cls


def loadGame(name: str) -> Game:
    """The game registered as `name`, made new."""
    return GAMES.get(name)()
