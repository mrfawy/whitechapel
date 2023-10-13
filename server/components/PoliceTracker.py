from typing import Dict, List
from pymitter import EventEmitter

import logging
from commands.PoliceCommands import PoliceActor
from components.ActiveActorTracker import Actor
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackLocation
from components.graph.PoliceGraph import PoliceGraph, PoliceLocation
from events.GameEvent import ActorType

from events.PoliceEvent import PolicePlaced

import GraphTraversal as gt
import networkx as nx


class PoliceTracker:
    def __init__(self, ee: EventEmitter, gPolice: PoliceGraph, gBoard: BoardGraph):
        super(PoliceTracker, self).__init__()
        self.ee = ee
        self.gPolice = gPolice
        self.gBoard = gBoard
        self.reset()
        self.ee.on(PolicePlaced.id, self.onPolicePlaced)

    def reset(self):
        self.policeLoc: Dict[ActorType, PoliceLocation] = {}

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed at:@{ev.at}")
        self.policeLoc[ev.actor.actorType] = ev.at

    def getPossibleMoves(self, actorType: ActorType) -> List[PoliceLocation]:
        # get adjacent crossing
        src = self.policeLoc[actorType]
        adj = self.gPolice.getAdjCross(src)
        # drop if occupied by another police
        occupiedByOthers = [v.id for k, v in self.policeLoc.items() if actorType != k]

        out = [t for t in adj if t.id not in occupiedByOthers]

        return out

    def getSearchableSpots(self, actorType: ActorType) -> List[JackLocation]:
        # get adjacent spots
        return self.gBoard.adjJackLocations(self.policeLoc[actorType])
