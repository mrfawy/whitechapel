from pydantic import BaseModel

from commands.Command import Command


class PoliceLocation(BaseModel):
    id: int


class PoliceActor(BaseModel):
    id: str


class PlacePolice(Command):
    def __init__(self, police: PoliceActor, loc: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.loc = loc
