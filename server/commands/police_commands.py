from dataclasses import dataclass, field

from commands.command import Command
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.actor import Actor


@dataclass
class MovePolice(Command):
    police: Actor
    to: PoliceLocation


@dataclass
class PoliceSearch(Command):
    """Search an adjacent spot. `clue`: the result, when Jack is reported
    (GameOptions.jackReported); otherwise the engine knows it from Jack's trail.
    The result isn't part of the move: it takes no part in comparing."""

    police: Actor
    at: JackLocation
    clue: bool | None = field(default=None, compare=False)


@dataclass
class PoliceArrest(Command):
    """Arrest at an adjacent spot. `arrested`: the result, when Jack is reported
    (not part of the move, like a search's clue)."""

    police: Actor
    at: JackLocation
    arrested: bool | None = field(default=None, compare=False)
