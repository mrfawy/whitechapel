from typing import Dict, List
from pydantic import BaseModel
from pymitter import EventEmitter

import networkx as nx
from components.graph.JackLocation import JackLocation
from components.graph.JackGraph import JackGraph
from events.GameEvent import (
    ActorActivated,
    ActorType,
    MultiSpotActivated,
    SpotActivated,
)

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
        self.ee.on(MultiSpotActivated.id, self.onMultiSpotActivated)

    def reset(self):
        self.activeSpots: List[JackLocation] = None

    def onSpotActivated(self, ev: SpotActivated):
        self.activeSpots = [ev.spot]

    def onMultiSpotActivated(self, ev: MultiSpotActivated):
        self.activeSpots = ev.spots
