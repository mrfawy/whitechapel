from pymitter import EventEmitter

from commands.police_commands import PoliceActor
from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation
from components.track.active_actor_tracker import ActiveActorTracker
from components.track.active_crossing_tracker import ActiveCrossingTracker
from components.track.active_spot_tracker import ActiveSpotTracker
from components.track.actor import Actor
from components.track.belief_tracker import BeliefTracker
from components.track.jack_tracker import JackTracker
from components.track.move_tracker import MoveTracker
from components.track.night_tracker import NightTracker
from components.track.police_tracker import PoliceTracker
from components.track.public_record_tracker import PublicRecordTracker
from components.track.special_move_tracker import SpecialMoveTracker


class TrackingFacade:
    def __init__(self, ee: EventEmitter, graphFacade: GraphFacade, seed=None, belief: bool = True):
        super().__init__()
        self.ee = ee
        self.graphFacade = graphFacade
        self.nightTracker = NightTracker(self.ee)
        self.moveTracker = MoveTracker(self.ee)
        self.policeTracker = PoliceTracker(self.ee, self.graphFacade)
        # The belief tracker must register for JackMoved BEFORE JackTracker: when Jack
        # reaches his hideout, JackTracker's handler starts the next night (new kill,
        # new police) inside the same JackMoved dispatch. pymitter calls listeners in
        # registration order.
        self.beliefTracker = BeliefTracker(
            self.ee,
            self.policeTracker,
            self.moveTracker,
            self.graphFacade,
            seed=seed,
            enabled=belief,
        )
        self.jackTracker = JackTracker(self.ee, self.graphFacade)
        self.specialMoveTracker = SpecialMoveTracker(self.ee)
        self.publicRecord = PublicRecordTracker(self.ee)
        self.activeActorTracker = ActiveActorTracker(self.ee)
        self.activeSpotTracker = ActiveSpotTracker(self.ee)
        self.activeCrossingTracker = ActiveCrossingTracker(self.ee)

    def getJackLoc(self) -> JackLocation:
        return self.jackTracker.jackLoc

    def getJackLocBelief(self) -> dict[JackLocation, float]:
        return self.beliefTracker.calcBelief()

    def getJackGoal(self) -> JackLocation:
        return self.jackTracker.jackGoal

    def getAllPoliceLocations(self) -> list[PoliceLocation]:
        return self.policeTracker.getAllPoliceLocations()

    def getPoliceLocation(self, actor: PoliceActor) -> PoliceLocation:
        return self.policeTracker.getPoliceLoc(actor.actorType)

    def getActiveActor(self) -> Actor:
        return self.activeActorTracker.activeActor

    def getNight(self) -> int:
        return self.nightTracker.currentNight

    def getMove(self) -> int:
        return self.moveTracker.currentMove

    def isLastNight(self) -> bool:
        return self.nightTracker.isLastNight()

    def priorKills(self) -> list[JackLocation]:
        return self.jackTracker.priorKills()

    def isClue(self, at: JackLocation) -> bool:
        return self.jackTracker.isClue(at)

    def getActiveSpots(self) -> list[JackLocation]:
        return self.activeSpotTracker.activeSpots

    def getActiveCrossings(self) -> list[PoliceLocation]:
        return self.activeCrossingTracker.activeCrossings
