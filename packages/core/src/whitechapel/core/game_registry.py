"""The games, by name. A game class registers itself under its `name`, and a
command names it (--game, a config file's `game` key); its package names the
game's module in the "whitechapel.games" entry points (core/registry.py):

    @GAMES.register
    class ToyGame:
        name = "toy"

    game = GAMES.load("toy")
"""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.game import Game
from whitechapel.core.registry import Registry

GameClass = TypeVar("GameClass", bound=type)


GAMES_GROUP = "whitechapel.games"


class GameRegistry(Registry[str, Callable[[], Game]]):
    """The games, each under its `name` and made with no arguments."""

    def __init__(self):
        super().__init__("game", GAMES_GROUP)

    def register(self, cls: GameClass) -> GameClass:
        """A class decorator: the game is registered under its `name`."""
        self.add(cls.name, cls)
        return cls

    def load(self, name: str) -> Game:
        """The game registered as `name`, made new."""
        return self.get(name)()


GAMES = GameRegistry()
