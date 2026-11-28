from pydantic import BaseModel

from commands.Command import Command
from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation
from events.GameEvent import ActorType


class PoliceActor(BaseModel):
    actorType: ActorType


class PlacePolice(Command):
    def __init__(self, police: PoliceActor, loc: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.loc = loc


class MovePolice(Command):
    def __init__(self, police: PoliceActor, to: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.to = to


class PoliceSearch(Command):
    def __init__(self, police: PoliceActor, at: JackLocation):
        super(Command, self).__init__()
        self.police = police
        self.at = at


class PoliceArrest(Command):
    def __init__(self, police: PoliceActor, at: JackLocation):
        super(Command, self).__init__()
        self.police = police
        self.at = at
