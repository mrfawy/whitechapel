from components.graph.police_location import PoliceLocation
from components.track.actor import Actor
from events.game_events import Event


class PolicePlaced(Event):
    id = "police.placed"

    def __init__(self, actor: Actor, at: PoliceLocation):
        super().__init__()
        self.actor = actor
        self.at = at


class ArrestFailed(Event):
    """Public: an arrest was attempted at `at` and Jack was not there."""

    id = "police.arrest.failed"

    def __init__(self, police: Actor, at):
        super().__init__()
        self.police = police
        self.at = at


class PoliceMoved(Event):
    id = "police.moved"

    def __init__(self, police: Actor, to: PoliceLocation):
        super().__init__()
        self.police = police
        self.to = to
