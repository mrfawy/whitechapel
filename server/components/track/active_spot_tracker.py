from pymitter import EventEmitter

from components.graph.jack_location import JackLocation
from events.game_events import (
    MultiSpotActivated,
)


class ActiveSpotTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee
        self.reset()

        self.ee.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def reset(self):
        self.activeSpots: list[JackLocation] = []

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
