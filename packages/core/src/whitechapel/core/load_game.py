import importlib
from importlib.metadata import entry_points

from whitechapel.core.game import Game

GAMES_GROUP = "whitechapel.games"  # the entry-point group a package registers its games in


def loadGame(spec: str) -> Game:
    """The game a command trains (config files' `game` key): a name a package
    registers in the "whitechapel.games" entry-point group ("whitechapel", "toy"),
    or "<module>:<class>" for a game no package registers. The class is imported
    and made with no arguments."""
    module, _, name = spec.partition(":")
    if not name:
        return loadRegistered(spec)
    if not module:
        raise ValueError(f"a game is a registered name or <module>:<class>, not {spec!r}")
    try:
        found = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"no game {spec!r}: {e}") from e
    return found()


def loadRegistered(name: str) -> Game:
    """The game a package registers under this name."""
    registered = entry_points(group=GAMES_GROUP, name=name)
    if not registered:
        known = sorted(e.name for e in entry_points(group=GAMES_GROUP))
        raise ValueError(f"no game {name!r}: the registered games are {known}")
    if len(registered) > 1:
        raise ValueError(f"game {name!r} is registered by several packages: {[e.value for e in registered]}")
    try:
        found = next(iter(registered)).load()
    except (ImportError, AttributeError) as e:
        raise ValueError(f"no game {name!r}: {e}") from e
    return found()
