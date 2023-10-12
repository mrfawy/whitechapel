from typing import Dict, List
from pydantic import BaseModel
from pymitter import EventEmitter

import networkx as nx
from commands.JackCommands import JackLocation
from components.graph.JackGraph import JackGraph
from events.GameEvent import ActorActivated, ActorType

from events.JackEvent import JackPlaced, JackSelectedHideout
import logging

import GraphLoader as gl

from enum import Enum


class Actor(BaseModel):
    actorType: ActorType


class ActiveActorTracker:
    def __init__(self, ee: EventEmitter):
        super(ActiveActorTracker, self).__init__()
        self.ee = ee

        self.reset()

        self.ee.on(ActorActivated.id, self.onActorActivated)

    def reset(self):
        self.activeActor: Actor = None

    def getActivePoliceIdx(self):
        if self.activeActor.actorType.startswith("police"):
            return int(self.activeActor.actorType.split("_")[1])  # police_*
        else:
            return -1

    def onActorActivated(self, ev: ActorActivated):
        self.activeActor = Actor(actorType=ev.actorType)
