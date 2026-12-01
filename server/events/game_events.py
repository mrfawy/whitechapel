from enum import Enum

from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation


class Event:
    """A game event; `id` (a class attribute) is the name it is emitted under."""

    id: str = ""


class GameReset(Event):
    id = "game.reset"

    def __init__(self):
        super().__init__()


class ActorType(str, Enum):
    jack = "jack"
    police_1 = "Police-1"
    police_2 = "Police-2"
    police_3 = "Police-3"
    police_4 = "Police-4"
    police_5 = "Police-5"


class NightAdvanced(Event):
    id = "game.night.advanced"

    def __init__(self, night: int):
        super().__init__()
        self.night = night


class ActorActivated(Event):
    id = "game.actor.activate"

    def __init__(self, actorType: ActorType):
        super().__init__()
        self.actorType = actorType


class MultiSpotActivated(Event):
    id = "game.spot.multi-activate"

    def __init__(self, spots: list[JackLocation]):
        super().__init__()
        self.spots = spots


class MultiCrossingActivated(Event):
    id = "game.cross.multi-activate"

    def __init__(self, crossings: list[PoliceLocation]):
        super().__init__()
        self.crossings = crossings
