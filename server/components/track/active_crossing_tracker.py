from pymitter import EventEmitter

from components.graph.police_location import PoliceLocation
from events.game_events import MultiCrossingActivated


class ActiveCrossingTracker:
    def __init__(self, ee: EventEmitter):
        self.activeCrossings: list[PoliceLocation] = []
        ee.on(MultiCrossingActivated.id, self.onMultiCrossingActivated)

    def onMultiCrossingActivated(self, ev: MultiCrossingActivated):
        self.activeCrossings = ev.crossings
