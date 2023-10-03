from commands.PoliceCommands import PoliceActor, PoliceLocation
from events.GameEvent import Event


class PolicePlaced(Event):
    id = "police.placed"

    def __init__(self, actor: PoliceActor, at: PoliceLocation):
        super(PolicePlaced, self).__init__(id)
        self.actor = actor
        self.at = at
