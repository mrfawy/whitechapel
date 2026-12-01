from pydantic import BaseModel

from commands.command import Command
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.actor_type import ActorType


class PoliceActor(BaseModel):
    actorType: ActorType


class MovePolice(Command):
    def __init__(self, police: PoliceActor, to: PoliceLocation):
        super(Command, self).__init__()
        self.police = police
        self.to = to


class PoliceSearch(Command):
    """Search an adjacent spot. `clue`: the result, when Jack is reported
    (GameOptions.jackReported); otherwise the engine knows it from Jack's trail."""

    def __init__(self, police: PoliceActor, at: JackLocation, clue: bool | None = None):
        super(Command, self).__init__()
        self.police = police
        self.at = at
        self.clue = clue


class PoliceArrest(Command):
    """Arrest at an adjacent spot. `arrested`: the result, when Jack is reported."""

    def __init__(self, police: PoliceActor, at: JackLocation, arrested: bool | None = None):
        super(Command, self).__init__()
        self.police = police
        self.at = at
        self.arrested = arrested
