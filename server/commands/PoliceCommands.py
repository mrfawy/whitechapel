from typing import Optional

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
    """Search an adjacent spot. `clue`: the result, when Jack is reported
    (GameOptions.jackReported); otherwise the engine knows it from Jack's trail."""

    def __init__(self, police: PoliceActor, at: JackLocation, clue: Optional[bool] = None):
        super(Command, self).__init__()
        self.police = police
        self.at = at
        self.clue = clue


class PoliceArrest(Command):
    """Arrest at an adjacent spot. `arrested`: the result, when Jack is reported."""

    def __init__(self, police: PoliceActor, at: JackLocation, arrested: Optional[bool] = None):
        super(Command, self).__init__()
        self.police = police
        self.at = at
        self.arrested = arrested
