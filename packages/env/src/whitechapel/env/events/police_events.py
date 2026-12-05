from dataclasses import dataclass
from typing import ClassVar

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.events.event import Event


@dataclass(frozen=True)
class PolicePlaced(Event):
    id: ClassVar[str] = "police.placed"

    actor: Actor
    at: PoliceLocation


@dataclass(frozen=True)
class ArrestFailed(Event):
    """Public: an arrest was attempted at `at` and Jack was not there."""

    id: ClassVar[str] = "police.arrest.failed"

    police: Actor
    at: JackLocation


@dataclass(frozen=True)
class PoliceMoved(Event):
    id: ClassVar[str] = "police.moved"

    police: Actor
    to: PoliceLocation
