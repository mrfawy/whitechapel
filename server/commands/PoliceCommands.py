from pydantic import BaseModel

from commands.Command import Command
from components.PoliceGraph import PoliceLocation


class PoliceActor(BaseModel):
    idx: int


class PlacePolice(Command):
    def __init__(self, police: PoliceActor, loc: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.loc = loc
