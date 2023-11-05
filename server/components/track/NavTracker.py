from typing import Dict, List
import networkx as nx
from pymitter import EventEmitter

from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.MoveTracker import MoveTracker
from components.track.PoliceTracker import PoliceTracker
from events.JackEvent import ClueFound, EmptyFound, JackKilled, JackMoved
import numpy as np


# calculating possible paths (jackLoc belief)
class NavTracker:
    def __init__(
        self,
        ee: EventEmitter,
        policeTracker: PoliceTracker,
        moveTracker: MoveTracker,
        gf: GraphFacade,
    ):
        super(NavTracker, self).__init__()
        self.ee = ee
        self.policeTracker = policeTracker
        self.moveTracker = moveTracker
        self.gf = gf
        self.reset()
        self.ee.on(JackMoved.id, self.onJackMoved)
        self.ee.on(JackKilled.id, self.onJackKilled)

        self.ee.on(ClueFound.id, self.onClueFound)
        self.ee.on(EmptyFound.id, self.onEmptyFound)

    def reset(self):
        self.nav = nx.DiGraph()

    def asJackLoc(self, n) -> JackLocation:
        return self.gf.gJack.populateJackLoc(n)

    def onJackKilled(self, ev: JackKilled):
        self.addNode(ev.at)

    def onJackMoved(self, ev: JackMoved):
        for l in self.getExtendFrom():
            for p in self.gf.getPossibleNormalMoves(
                l, self.policeTracker.getAllPoliceLocations()
            ):
                self.extendTo(l, p)

    def onClueFound(self, ev: ClueFound):
        clue = ev.at
        kstep = self.moveTracker.currentMove - self.moveTracker.startMove
        tobeRemoved = list()
        for v in self.nav.nodes:
            if self.asJackLoc(v) not in self.getStartFrom():
                # kill->clue->node ; remove any node not reachable from clue
                if not nx.has_path(self.nav, clue.id, v):
                    tobeRemoved.append(v)

                # if it takes longer to reach kill->clue->node than total steps
                else:
                    s = self.getStartFrom()[0].id
                    sc = nx.shortest_path_length(self.nav, s, clue.id)
                    cv = nx.shortest_path_length(self.nav, clue.id, v)
                    if sc + cv > kstep:
                        tobeRemoved.append(v)

        self.nav.remove_nodes_from(list(set(tobeRemoved)))

    def onEmptyFound(self, ev: EmptyFound):
        if self.nav.has_node(ev.at.id):
            self.nav.remove_node(ev.at.id)

        # remove unreachable Nodes
        unreachables = list()
        for s in self.getStartFrom():
            for v in self.nav.nodes:
                if not nx.has_path(self.nav, s.id, v):
                    unreachables.append(v)

        self.nav.remove_nodes_from(unreachables)

    def addNode(self, l: JackLocation):
        if l.id not in self.nav.nodes:
            self.nav.add_node(l.id, **self.gf.gJack.gJack.nodes[l.id])

    def extendTo(self, src: JackLocation, dst: JackLocation):
        if dst not in self.getStartFrom():
            self.addNode(src)
            self.addNode(dst)
            self.nav.add_edge(src.id, dst.id)

    # any possible last loc frontier
    def getExtendFrom(self) -> List[JackLocation]:
        extendFrom = [
            self.asJackLoc(n) for n in self.nav.nodes if self.nav.out_degree[n] == 0
        ]
        return extendFrom

    # entries to graph (kills)
    def getStartFrom(self) -> List[JackLocation]:
        startFrom = [
            self.asJackLoc(n) for n in self.nav.nodes if self.nav.in_degree[n] == 0
        ]
        return startFrom

    def defaultBelief(self) -> Dict[JackLocation, float]:
        return {l: 0 for l in self.gf.getAllSpots()}

    def calcDist(self):
        dist: Dict[JackLocation, int] = {}
        for u in self.getStartFrom():
            shortestPaths = nx.shortest_path_length(self.nav, source=u.id)
            for v, _ in shortestPaths.items():
                v = self.asJackLoc(v)
                if v not in dist:
                    dist[v] = shortestPaths[v.id]
                else:
                    dist[v] = min(jackLoc_belief[v], shortestPaths[v.id])

        return dist

    def calcBelief(self):
        # scoring as softmax
        dist = self.calcDist()
        jackLoc_belief = self.scoredAsSoftMax(dist)

        # populate nodes outside navGraph as zeros
        for v in self.defaultBelief():
            if v not in jackLoc_belief:
                jackLoc_belief[v] = 0

        return jackLoc_belief

    def scoredAsSoftMax(
        self, bel: Dict[JackLocation, float]
    ) -> Dict[JackLocation, float]:
        out = {}
        denom = np.sum(np.exp([v for v in bel.values()]))
        for k, v in bel.items():
            out[k] = np.exp(v) / denom
        return out
