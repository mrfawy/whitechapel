from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.JackGraph import JackGraph

from events.JackEvent import JackPlaced
import logging

import GraphLoader as gl


class JackTracker:
    def __init__(self, ee: EventEmitter, gJack: JackGraph):
        super(JackTracker, self).__init__()
        self.ee = ee
        self.gJack = gJack
        self.jackLoc: JackLocation = None

        self.ee.on(JackPlaced.id, self.onJackPlaced)

    def getJackExactLoc(self):
        return self.jackLoc

    def getJackBeliefLoc(self):
        pass

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"Jack placed at:{ev.at}")
        self.belief = {}
        self.belief[ev.at.id] = 1
        self.jackLoc = ev.at
