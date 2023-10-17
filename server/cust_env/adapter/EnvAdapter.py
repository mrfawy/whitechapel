from typing import Dict, List
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackNormal
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.graph.BoardLocation import BoardLocation
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackGraph, JackLocation
from components.graph.PoliceGraph import PoliceGraph
from components.track.ActiveActorTracker import ActiveActorTracker, Actor
from components.track.TrackingFacade import TrackingFacade
from cust_env.SpaceFactory import SpaceFactory
import numpy as np

from events.GameEvent import ActorType


class EnvAdapter:
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(EnvAdapter, self).__init__()
        self.jackLoc_idx_n = {}
        self.trackingFacade = tf
        self.graphFacade = gf
        for n in gf.getAllSpots():
            self.jackLoc_idx_n[n.idx] = n

        self.policeLoc_idx_n = {}
        for n in gf.getAllCrossings():
            self.policeLoc_idx_n[n.idx] = n

    def actorToIdx(self, actor: Actor):
        if actor.actorType.startswith("police"):
            return int(actor.actorType.split("_")[1])  # police_*
        else:
            return 0  # no police is currently active

    def belief2Vec(self, bel: Dict[JackLocation, float]) -> List[float]:
        out = [0.0] * len(self.jackLoc_idx_n.keys())
        for k in bel:
            out[k.idx] = bel[k]
        return out
