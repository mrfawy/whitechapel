from commands.PoliceCommands import PoliceActor
from components.graph.PoliceLocation import PoliceLocation
from events.GameEvent import Event


class PolicePlaced(Event):
    id = "police.placed"

    def __init__(self, actor: PoliceActor, at: PoliceLocation):
        super(PolicePlaced, self).__init__(id)
        self.actor = actor
        self.at = at


class ArrestFailed(Event):
    """Public: an arrest was attempted at `at` and Jack was not there."""

    id = "police.arrest.failed"

    def __init__(self, police: PoliceActor, at):
        super(ArrestFailed, self).__init__(id)
        self.police = police
        self.at = at


class PoliceMoved(Event):
    id = "police.moved"

    def __init__(self, police: PoliceActor, to: PoliceLocation):
        super(PoliceMoved, self).__init__(id)
        self.police = police
        self.to = to
