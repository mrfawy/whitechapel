from pymitter import EventEmitter

from commands.PoliceCommands import PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.graph.PoliceLocation import PoliceLocation
from components.track.ActiveActorTracker import ActiveActorTracker
from components.track.ActiveCrossingTracker import ActiveCrossingTracker
from components.track.ActiveSpotTracker import ActiveSpotTracker
from components.track.Actor import Actor
from components.track.BeliefTracker import BeliefTracker
from components.track.JackTracker import JackTracker
from components.track.MoveTracker import MoveTracker
from components.track.NightTracker import NightTracker
from components.track.PoliceTracker import PoliceTracker
from components.track.PublicRecordTracker import PublicRecordTracker
from components.track.SpecialMoveTracker import SpecialMoveTracker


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

    def getJackGoalBelief(self) -> dict[JackLocation, float]:
        return self.beliefTracker.calcHideoutBelief()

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

    def isLastMove(self) -> bool:
        return self.moveTracker.isLastMove()

    def priorKills(self) -> list[JackLocation]:
        return self.jackTracker.priorKills()

    def isClue(self, at: JackLocation) -> bool:
        return self.jackTracker.isClue(at)

    def getActiveSpots(self) -> list[JackLocation]:
        return self.activeSpotTracker.activeSpots

    def getActiveCrossings(self) -> list[PoliceLocation]:
        return self.activeCrossingTracker.activeCrossings
