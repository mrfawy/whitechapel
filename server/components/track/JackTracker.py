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
        self.nav = None
        self.jackHistory = []
        self.killHistory = []
        self.clueHistory = []

        self.reset()

        self.ee.on(JackPlaced.id, self.onJackPlaced)
        self.ee.on(JackMoved.id, self.onJackMoved)
        self.ee.on(JackSelectedHideout.id, self.onJackSelectedHideout)
        self.ee.on(ClueFound.id, self.onClueFound)
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def defaultBelief(self) -> Dict[JackLocation, float]:
        return {l: 0 for l in self.graphFacade.getAllSpots()}

    def reset(self):
        self.jackLoc: JackLocation = None
        self.jackLoc_belief: Dict[JackLocation, float] = self.defaultBelief()

        self.jackGoal: JackLocation = None
        self.jackGoal_belief: Dict[JackLocation, float] = self.defaultBelief()
        self.nav = nt.create()

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
        self.jackHistory = [ev.at]
        self.killHistory.append(ev.at)
        self.jackLoc_belief = {l: 0 for l in self.graphFacade.getAllSpots()}
        self.jackLoc_belief[ev.at] = 1
        self.jackLoc = ev.at
        self.nav.add_node(ev.at.id)
        # update belief
        self.excludeFromHideoutBelief([self.jackLoc])

    def priorKills(self) -> List[JackLocation]:
        return self.killHistory

    def onJackMoved(self, ev: JackMoved):
        logging.info(f"jack: moved from:{self.jackLoc.label}-> to:{ev.to.label}")
        self.jackHistory.append(ev.to)
        self.jackLoc = ev.to
        # jack made it to goal
        if self.jackLoc == self.jackGoal:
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
