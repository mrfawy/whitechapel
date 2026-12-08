from dataclasses import dataclass
from typing import ClassVar

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.events.event import Event


@dataclass(frozen=True)
class GameReset(Event):
    id: ClassVar[str] = "game.reset"


@dataclass(frozen=True)
class NightAdvanced(Event):
    id: ClassVar[str] = "game.night.advanced"

    night: int


@dataclass(frozen=True)
class ActorActivated(Event):
    id: ClassVar[str] = "game.actor.activate"

    actorType: ActorType


@dataclass(frozen=True)
class MultiSpotActivated(Event):
    id: ClassVar[str] = "game.spot.multi-activate"

    spots: list[JackLocation]


@dataclass(frozen=True)
class MultiCrossingActivated(Event):
    id: ClassVar[str] = "game.cross.multi-activate"

    crossings: list[PoliceLocation]
