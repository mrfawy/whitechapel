from typing import Dict, List
from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.graph.GraphFacade import GraphFacade
from components.graph.PoliceGraph import PoliceLocation
from components.track.PoliceTracker import PoliceTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from events.GameEvent import GameReset, NightAdvanced

from events.JackEvent import (
    ClueFound,
    JackArrivedHideout,
    JackKilled,
    MoveKind,
    JackMoved,
    JackPlaced,
    JackSelectedHideout,
    MoveAdvanced,
)
import logging


import NavTree as nt
import GraphTraversal as gt
import networkx as nx


class JackTracker:
    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade):
        super(JackTracker, self).__init__()
        self.ee = ee
        self.graphFacade = graphFacade
        self.jackHistory = []
        self.killHistory = []
        self.clueHistory = []

        self.reset()

        self.ee.on(JackPlaced.id, self.onJackPlaced)
        self.ee.on(JackMoved.id, self.onJackMoved)
        self.ee.on(JackKilled.id, self.onJackKilled)
        self.ee.on(JackSelectedHideout.id, self.onJackSelectedHideout)
        self.ee.on(ClueFound.id, self.onClueFound)
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def reset(self):
        self.jackLoc: JackLocation = None

        self.jackGoal: JackLocation = None
        self.jackGoal_belief: Dict[JackLocation, float] = {}

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
        self.jackHistory = [ev.at]
        self.killHistory.append(ev.at)
        self.jackLoc = ev.at
        # update belief
        self.excludeFromHideoutBelief([self.jackLoc])

    def onJackKilled(self, ev: JackKilled):
        # Night 3, the double event: the second kill takes the next cell on the
        # move track and Jack escapes from there (rulebook p. 21). Both crime
        # scenes are on his sheet tonight, so both count as clues.
        if self.jackLoc is not None and ev.at != self.jackLoc:
            self.jackLoc = ev.at
            self.jackHistory.append(ev.at)
            self.killHistory.append(ev.at)

    def priorKills(self) -> List[JackLocation]:
        return self.killHistory

    def onJackMoved(self, ev: JackMoved):
        logging.info(f"jack: moved from:{self.jackLoc.label}-> to:{ev.to.label}")
        self.jackHistory.append(ev.to)
        self.jackLoc = ev.to
        # todo: update beliefs
        # jack moved normal

        # jack made it to goal; only a normal move onto the hideout counts
        # (rulebook p. 19: the last move into the hideout must be normal)
        if self.jackLoc == self.jackGoal and ev.kind == MoveKind.normal:
            self.ee.emit(JackArrivedHideout.id, JackArrivedHideout(at=self.jackGoal))
        else:
            self.ee.emit(MoveAdvanced.id, MoveAdvanced())

    def onClueFound(self, ev: ClueFound):
        logging.info(f"Clue Found at:{ev.at}")
        self.clueHistory.append(ev.at)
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
        hideouts = self.graphFacade.getPossibleHideouts()
        n = len(hideouts)
        self.jackGoal_belief = {l: 0 for l in self.graphFacade.getAllSpots()}
        for h in hideouts:
            self.jackGoal_belief[h] = 1.0 / n

    def isClue(self, at: JackLocation) -> bool:
        return at in self.jackHistory

    def onNightAdvanced(self, ev: NightAdvanced):
        self.clueHistory = []
