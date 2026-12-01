from pymitter import EventEmitter

from components.graph.police_location import PoliceLocation
from events.game_events import (
    MultiCrossingActivated,
)


class ActiveCrossingTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee
        self.reset()

        self.ee.on(MultiCrossingActivated.id, self.onMultiCrossingActivated)

    def reset(self):
        self.activeCrossings: list[PoliceLocation] = []

    def onMultiCrossingActivated(self, ev: MultiCrossingActivated):
        self.activeCrossings = ev.crossings
