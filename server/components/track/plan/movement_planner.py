from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.tracking_facade import TrackingFacade


class MovementPlanner:
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super().__init__()
        self.tf = tf
        self.gf = gf

    def getPossibleNormalMoves(self) -> list[JackLocation]:
        jackLoc = self.tf.getJackLoc()
        policeLocations = self.tf.getAllPoliceLocations()
        return self.gf.getPossibleNormalMoves(jackLoc, policeLocations)

    def getPossiblePoliceMoves(self) -> list[PoliceLocation]:
        at = self.tf.policeTracker.getPoliceLoc(self.tf.getActiveActor().actorType)
        out = []
        if at:
            other = [loc for loc in self.tf.getAllPoliceLocations() if loc != at]
            out = [c for c in self.gf.getAdjCross(at) if c not in other]
        return out
