from pymitter import EventEmitter

from components.graph.JackLocation import JackLocation
from events.GameEvent import (
    MultiSpotActivated,
)


class ActiveSpotTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee
        self.reset()

        self.ee.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def reset(self):
        self.activeSpots: list[JackLocation] = None

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
