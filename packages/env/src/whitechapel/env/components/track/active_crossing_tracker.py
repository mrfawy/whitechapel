from pymitter import EventEmitter

from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.events.game_events import MultiCrossingActivated


class ActiveCrossingTracker:
    def __init__(self, events: EventEmitter):
        self.activeCrossings: list[PoliceLocation] = []
        events.on(MultiCrossingActivated.id, self.onMultiCrossingActivated)

    def onMultiCrossingActivated(self, ev: MultiCrossingActivated):
        self.activeCrossings = ev.crossings
