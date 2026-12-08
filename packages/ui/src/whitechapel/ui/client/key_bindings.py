import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

import pygame

from whitechapel.env.components.track.move_track import TIMES_OF_CRIME


@dataclass(frozen=True)
class KeyBindings:
    """The pygame client's keys, one per action, as pygame key codes. They're
    read from a TOML file (`load`, keys.toml next to this file by default) that
    names every action's key as pygame names keys ("u", "space", "escape",
    "left"); a key presses the button it's shown on, while that button is enabled."""

    undo: int
    redo: int
    next: int  # the next move: plays the suggestion, or steps a paused watched game
    pause: int
    belief: int  # cycles the police belief overlay
    cancel: int
    found: int  # a search's clue, or an arrest's catch: the suggested one's, or the one entered
    nothing: int  # an empty search, or an arrest of nobody
    times: tuple[int, ...]  # the Time of the Crime in a night's setup, I to V

    @staticmethod
    def file() -> Path:
        return Path(__file__).with_name("keys.toml")  # a client setting, kept with the client

    @staticmethod
    def load(path: Path | None = None) -> "KeyBindings":
        """The bindings of a keys file; ValueError names what's wrong in it."""
        path = path or KeyBindings.file()
        try:
            table = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{path}: {e}") from e
        actions = [field.name for field in fields(KeyBindings)]
        unknown = sorted(set(table) - set(actions))
        missing = [action for action in actions if action not in table]
        if unknown or missing:
            raise ValueError(f"{path}: unknown actions {unknown}, missing actions {missing}; the actions are {actions}")
        names = table["times"]
        if not isinstance(names, list) or len(names) != len(TIMES_OF_CRIME):
            raise ValueError(f"{path}: times: a list of {len(TIMES_OF_CRIME)} keys, one per Time of the Crime (I to V)")
        pygame.init()  # the key names are looked up in pygame's keyboard tables; a second init does nothing
        codes = {action: keyCode(path, action, table[action]) for action in actions if action != "times"}
        times = tuple(keyCode(path, "times", name) for name in names)
        taken: dict[int, str] = {}
        bound = [(action, code, table[action]) for action, code in codes.items()]
        bound += [(f"times {i}", code, name) for i, (code, name) in enumerate(zip(times, names, strict=True), start=1)]
        for action, code, name in bound:
            if code in taken:
                raise ValueError(f"{path}: {action} and {taken[code]} both use {name!r}")
            taken[code] = action
        return KeyBindings(**codes, times=times)


def keyCode(path: Path, action: str, name: object) -> int:
    if not isinstance(name, str):
        raise ValueError(f"{path}: {action}: {name!r} is not a key name")
    try:
        return pygame.key.key_code(name)
    except ValueError as e:
        raise ValueError(f"{path}: {action}: no key named {name!r} (pygame's names: u, space, escape, left)") from e
