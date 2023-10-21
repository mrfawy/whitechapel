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

    def __hash__(self):
        return hash(self.actorType)

    def __eq__(self, other):
        return self.actorType == other.actorType


class ActiveActorTracker:
    def __init__(self, ee: EventEmitter):
        super(ActiveActorTracker, self).__init__()
        self.ee = ee

        self.reset()

        self.ee.on(ActorActivated.id, self.onActorActivated)

    def reset(self):
        self.activeActor: Actor = None

    def onActorActivated(self, ev: ActorActivated):
        self.activeActor = Actor(actorType=ev.actorType)
