from dataclasses import dataclass


@dataclass
class Command:
    """A move, or a step of the game's setup. Commands are equal when they name
    the same move: legality is `command in legal`."""
