from typing import List
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation
from components.track.TrackingFacade import TrackingFacade


class MovementPlanner:
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(MovementPlanner, self).__init__()
        self.tf = tf
        self.gf = gf

    def getPossibleNormalMoves(self) -> List[JackLocation]:
        jackLoc = self.tf.getJackLoc()
        policeLocations = self.tf.getAllPoliceLocations()
        return self.gf.getPossibleNormalMoves(jackLoc, policeLocations)

    def getPossiblePoliceMoves(self) -> List[PoliceLocation]:
        at = self.tf.policeTracker.getPoliceLoc(self.tf.getActiveActor().actorType)
        out=[]
        if at:
            other = [l for l in self.tf.getAllPoliceLocations() if l != at]
            out = [c for c in self.gf.getAdjCross(at) if c not in other]
        return out
