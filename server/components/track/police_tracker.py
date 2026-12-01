import logging

from pymitter import EventEmitter

from components.graph.police_location import PoliceLocation
from components.track.actor_type import ActorType
from events.police_events import PoliceMoved, PolicePlaced


class PoliceTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee
        self.reset()
        self.ee.on(PolicePlaced.id, self.onPolicePlaced)
        self.ee.on(PoliceMoved.id, self.onPoliceMoved)

    def getPoliceLoc(self, actorType: ActorType) -> PoliceLocation | None:
        return self._policeLoc.get(actorType, None)

    def getAllPoliceLocations(self) -> list[PoliceLocation]:
        return [v for _, v in self._policeLoc.items()]

    def positions(self) -> dict[ActorType, PoliceLocation]:
        return dict(self._policeLoc)

    def reset(self):
        self._policeLoc: dict[ActorType, PoliceLocation] = {}

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed @{ev.at.id}")
        self._policeLoc[ev.actor.actorType] = ev.at

    def onPoliceMoved(self, ev: PoliceMoved):
        logging.info(f"{ev.police.actorType}: moved {self._policeLoc[ev.police.actorType].id}->{ev.to.id}")
        self._policeLoc[ev.police.actorType] = ev.to
