from pymitter import EventEmitter

from components.graph.JackLocation import JackLocation
from events.GameEvent import (
    MultiSpotActivated,
    SpotActivated,
)


class ActiveSpotTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee
        self.reset()

        self.ee.on(SpotActivated.id, self.onSpotActivated)
        self.ee.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def reset(self):
        self.activeSpots: list[JackLocation] = None

    def onSpotActivated(self, ev: SpotActivated):
        self.activeSpots = [ev.spot]

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
