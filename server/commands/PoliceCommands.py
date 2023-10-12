from pydantic import BaseModel

from commands.Command import Command
from components.graph.PoliceGraph import PoliceLocation
from events.GameEvent import ActorType


class PoliceActor(BaseModel):
    actorType: ActorType


class PlacePolice(Command):
    def __init__(self, police: PoliceActor, loc: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.loc = loc
