from pymitter import EventEmitter

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.events.game_events import MultiSpotActivated


class ActiveSpotTracker:
    def __init__(self, events: EventEmitter):
        self.activeSpots: list[JackLocation] = []
        events.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
