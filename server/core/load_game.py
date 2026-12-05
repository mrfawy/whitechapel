import importlib

from core.game import Game


def loadGame(spec: str) -> Game:
    """The game a command trains, named as "<module>:<class>" (config files'
    `game` key): the class is imported and made with no arguments."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"a game is named <module>:<class>, not {spec!r}")
    try:
        found = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"no game {spec!r}: {e}") from e
    return found()
