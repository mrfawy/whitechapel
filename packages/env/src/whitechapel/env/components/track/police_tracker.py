import logging

from pymitter import EventEmitter

from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.events.police_events import PoliceMoved, PolicePlaced

log = logging.getLogger(__name__)


class PoliceTracker:
    """Where each officer stands."""

    def __init__(self, events: EventEmitter):
        self._policeLoc: dict[ActorType, PoliceLocation] = {}
        events.on(PolicePlaced.id, self.onPolicePlaced)
        events.on(PoliceMoved.id, self.onPoliceMoved)

    def getPoliceLoc(self, actorType: ActorType) -> PoliceLocation | None:
        return self._policeLoc.get(actorType)

    def policeLocations(self) -> list[PoliceLocation]:
        return list(self._policeLoc.values())

    def positions(self) -> dict[ActorType, PoliceLocation]:
        return dict(self._policeLoc)

    def onPolicePlaced(self, ev: PolicePlaced):
        log.debug("%s placed on %s", ev.actor.actorType.value, ev.at.id)
        self._policeLoc[ev.actor.actorType] = ev.at

    def onPoliceMoved(self, ev: PoliceMoved):
        log.debug("%s moved %s -> %s", ev.police.actorType.value, self._policeLoc[ev.police.actorType].id, ev.to.id)
        self._policeLoc[ev.police.actorType] = ev.to
