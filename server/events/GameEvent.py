from enum import Enum

from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation


class Event:
    def __init__(self, id):
        super().__init__()
        self.id = id


class GameReset(Event):
    id = "game.reset"

    def __init__(self):
        super().__init__(id)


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
        super().__init__(id)
        self.night = night


class ActorActivated(Event):
    id = "game.actor.activate"

    def __init__(self, actorType: ActorType):
        super().__init__(id)
        self.actorType = actorType


class SpotActivated(Event):
    id = "game.spot.activate"

    def __init__(self, spot: JackLocation):
        super().__init__(id)
        self.spot = spot


class MultiSpotActivated(Event):
    id = "game.spot.multi-activate"

    def __init__(self, spots: list[JackLocation]):
        super().__init__(id)
        self.spots = spots


class MultiCrossingActivated(Event):
    id = "game.cross.multi-activate"

    def __init__(self, crossings: list[PoliceLocation]):
        super().__init__(id)
        self.crossings = crossings
