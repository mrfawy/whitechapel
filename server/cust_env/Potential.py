import numpy as np
import pydantic
import math
from components.graph.GraphFacade import GraphFacade

from components.track.TrackingFacade import TrackingFacade


class Potential:
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        self.trackingFacade = tf
        self.graphFacade = gf
        self.distToGoal: int = self.calcDistToGoal()
        self.distToAgents: int = self.clacDistToAgents()
        self.night: int = self.trackingFacade.getNight()

    def calcDistToGoal(self) -> int:
        return self.graphFacade.dist(
            self.trackingFacade.getJackLoc(), self.trackingFacade.jackTracker.jackGoal
        )

    def clacDistToAgents(self) -> float:
        dist = [
            self.graphFacade.distToAgent(self.trackingFacade.getJackLoc(), p)
            for p in self.trackingFacade.getAllPoliceLocations()
        ]
        return np.mean(dist).mean()
