from typing import Dict, List
from pydantic import BaseModel
from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.graph.JackGraph import JackGraph
from events.GameEvent import ActorActivated, ActorType, SpotActivated

from events.JackEvent import JackPlaced, JackSelectedHideout
import logging

import GraphLoader as gl

from enum import Enum


class ActiveSpotTracker:
    def __init__(self, ee: EventEmitter):
        super(ActiveSpotTracker, self).__init__()
        self.ee = ee
        self.reset()

        self.ee.on(SpotActivated.id, self.onSpotActivated)

    def reset(self):
        self.activeSpot: JackLocation = None

    def onSpotActivated(self, ev: SpotActivated):
        self.activeSpot = ev.spot
