from typing import Dict, List
from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.JackGraph import JackGraph

from events.JackEvent import JackPlaced, JackSelectedHideout
import logging

import GraphLoader as gl


class JackTracker:
    def __init__(self, ee: EventEmitter, gJack: JackGraph):
        super(JackTracker, self).__init__()
        self.ee = ee
        self.gJack = gJack
        self.jackLoc: JackLocation = None
        self.jackLoc_belief: Dict[JackLocation, float] = None

        self.jackGoal: JackLocation = None
        self.jackGoal_belief: Dict[JackLocation, float] = None

        self.ee.on(JackPlaced.id, self.onJackPlaced)
        self.ee.on(JackSelectedHideout.id, self.onJackSelectedHideout)

    def getJackExactLoc(self):
        return self.jackLoc

    def getJackBeliefLoc(self):
        pass

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
        self.jackLoc_belief = {}
        self.jackLoc_belief[ev.at] = 1
        self.jackLoc = ev.at

        # update belief
        self.excludeFromHideoutBelief([self.jackLoc])

    def excludeFromHideoutBelief(self, exclude: List[JackLocation]):
        for e in exclude:
            if e in self.jackGoal_belief:
                del self.jackGoal_belief[e]
        # updated n is smaller, higher probs
        n = len(self.jackGoal_belief)
        for k in self.jackGoal_belief:
            self.jackGoal_belief[k] = 1.0 / n

    def onJackSelectedHideout(self, ev: JackSelectedHideout):
        logging.info(f"Jack selected hideout at:{ev.at}")
        self.jackGoal = ev.at
        hideouts = self.gJack.getPossibleHideouts()
        n = len(hideouts)
        self.jackGoal_belief = {}
        for h in hideouts:
            self.jackGoal_belief[h] = 1.0 / n
