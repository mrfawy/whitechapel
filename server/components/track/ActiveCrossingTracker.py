from typing import Dict, List
from pymitter import EventEmitter

from components.graph.PoliceLocation import PoliceLocation
from events.GameEvent import (
    MultiCrossingActivated,
)


class ActiveCrossingTracker:
    def __init__(self, ee: EventEmitter):
        super(ActiveCrossingTracker, self).__init__()
        self.ee = ee
        self.reset()

        self.ee.on(MultiCrossingActivated.id, self.onMultiCrossingActivated)

    def reset(self):
        self.activeCrossings: List[PoliceLocation] = []

    def onMultiCrossingActivated(self, ev: MultiCrossingActivated):
        self.activeCrossings = ev.crossings
