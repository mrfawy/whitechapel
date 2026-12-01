from pymitter import EventEmitter

from components.graph.jack_location import JackLocation
from events.game_events import MultiSpotActivated


class ActiveSpotTracker:
    def __init__(self, ee: EventEmitter):
        self.activeSpots: list[JackLocation] = []
        ee.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
