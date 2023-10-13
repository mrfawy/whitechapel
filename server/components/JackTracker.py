from typing import Dict, List
from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.PoliceTracker import PoliceTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from events.GameEvent import GameReset

from events.JackEvent import ClueFound, JackMoved, JackPlaced, JackSelectedHideout
import logging


import NavTree as nt
import GraphTraversal as gt
import networkx as nx


class JackTracker:
    def __init__(self, ee: EventEmitter, gJack: JackGraph, gBoard: BoardGraph):
        super(JackTracker, self).__init__()
        self.ee = ee
        self.gJack = gJack
        self.gBoard = gBoard
        self.nav = None
        self.jackHistory = []

        self.reset()

        self.ee.on(JackPlaced.id, self.onJackPlaced)
        self.ee.on(JackMoved.id, self.onJackMoved)
        self.ee.on(JackSelectedHideout.id, self.onJackSelectedHideout)
        self.ee.on(ClueFound.id, self.onClueFound)

    def reset(self):
        self.jackLoc: JackLocation = None
        self.jackLoc_belief: Dict[JackLocation, float] = None

        self.jackGoal: JackLocation = None
        self.jackGoal_belief: Dict[JackLocation, float] = None
        self.nav = nt.create()

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
        self.jackHistory = [ev.at]
        self.jackLoc_belief = {l: 0 for l in self.gJack.getAllLocations()}
        self.jackLoc_belief[ev.at] = 1
        self.jackLoc = ev.at
        self.nav.add_node(ev.at.id)
        # update belief
        self.excludeFromHideoutBelief([self.jackLoc])

    def onJackMoved(self, ev: JackMoved):
        self.jackHistory.append(ev.to)
        self.jackLoc = ev.to

    def onClueFound(self, ev: ClueFound):
        logging.info(f"Clue Found at:{ev.at}")
        # todo update beliefs

    def excludeFromHideoutBelief(self, exclude: List[JackLocation]):
        for e in exclude:
            if e in self.jackGoal_belief:
                self.jackGoal_belief[e] = 0
        # find # of nodes with some prob >0
        nonZeroBel = [l for l, v in self.jackGoal_belief.items() if v > 0]
        n = len(nonZeroBel)
        for k in nonZeroBel:
            self.jackGoal_belief[k] = 1.0 / n

    def onJackSelectedHideout(self, ev: JackSelectedHideout):
        logging.info(f"Jack selected hideout at:{ev.at}")
        self.jackGoal = ev.at
        hideouts = self.gJack.getPossibleHideouts()
        n = len(hideouts)
        self.jackGoal_belief = {l: 0 for l in self.gJack.getAllLocations()}
        for h in hideouts:
            self.jackGoal_belief[h] = 1.0 / n

    def getPossibleNormalMoves(
        self,
        jackLoc: JackLocation,
        policeTracker: PoliceTracker,
    ) -> List[JackLocation]:
        node = jackLoc.id
        gJack: nx.Graph = self.gJack.gJack
        gBoard: nx.Graph = self.gBoard.gBoard
        policeLocations = [l.id for _, l in policeTracker.policeLoc.items()]
        res = list()
        for m in list(nx.neighbors(gJack, node)):
            # jack can't cross police
            subsetBoard = gt.subGraphSpotView(gBoard, [node, m])

            canCross = False
            for p in gt.allPaths(subsetBoard, node, m):
                intermediateCrossings = set([v for v in p if gt.isCrossing(gBoard, v)])

                if not intermediateCrossings.intersection(policeLocations):
                    canCross = True

            if canCross:
                res.append(m)

        out = [self.gJack.populateJackLoc(n) for n in res]

        return out
