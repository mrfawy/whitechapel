from typing import Dict, List, Optional
from pymitter import EventEmitter

import logging
from commands.PoliceCommands import PoliceActor
from components.graph.BoardGraph import BoardGraph
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.graph.PoliceGraph import PoliceGraph
from components.graph.PoliceLocation import PoliceLocation
from events.GameEvent import ActorType

from events.PoliceEvent import PoliceMoved, PolicePlaced

import GraphTraversal as gt
import networkx as nx


class PoliceTracker:
    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade):
        super(PoliceTracker, self).__init__()
        self.ee = ee
        self.graphFacade = graphFacade
        self.reset()
        self.ee.on(PolicePlaced.id, self.onPolicePlaced)
        self.ee.on(PoliceMoved.id, self.onPoliceMoved)

    def getPoliceLoc(self, actorType: ActorType) -> Optional[PoliceLocation]:
        return self._policeLoc[actorType] if actorType in self._policeLoc else None

    def getAllPoliceLocations(self) -> List[PoliceLocation]:
        return [v for _, v in self._policeLoc.items()]

    def reset(self):
        self._policeLoc: Dict[ActorType, PoliceLocation] = {}

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed @{ev.at.id}")
        self._policeLoc[ev.actor.actorType] = ev.at

    def onPoliceMoved(self, ev: PoliceMoved):
        logging.info(
            f"{ev.police.actorType}: moved {self._policeLoc[ev.police.actorType].id }->{ev.to.id}"
        )
        self._policeLoc[ev.police.actorType] = ev.to

    def getPossibleMoves(self, actorType: ActorType) -> List[PoliceLocation]:
        # get adjacent crossing
        src = self._policeLoc[actorType]
        adj = self.graphFacade.getAdjCross(src)
        # drop if occupied by another police
        occupiedByOthers = [v for k, v in self._policeLoc.items() if actorType != k]

        out = [t for t in adj if t not in occupiedByOthers]

        return out

    def getSearchableSpots(self, actorType: ActorType) -> List[JackLocation]:
        # get adjacent spots
        return self.graphFacade.adjSpots(self._policeLoc[actorType])
