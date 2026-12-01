import logging

from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.actor_type import ActorType
from events.police_events import PoliceMoved, PolicePlaced


class PoliceTracker:
    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade):
        super().__init__()
        self.ee = ee
        self.graphFacade = graphFacade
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

    def getPossibleMoves(self, actorType: ActorType) -> list[PoliceLocation]:
        # get adjacent crossing
        src = self._policeLoc[actorType]
        adj = self.graphFacade.getAdjCross(src)
        # drop if occupied by another police
        occupiedByOthers = [v for k, v in self._policeLoc.items() if actorType != k]

        return [t for t in adj if t not in occupiedByOthers]

    def getSearchableSpots(self, actorType: ActorType) -> list[JackLocation]:
        # get adjacent spots
        return self.graphFacade.adjSpots(self._policeLoc[actorType])
