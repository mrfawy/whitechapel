import logging
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import NightAdvanced
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig

from fsm.Hell import Hell


class Level2State(FSM):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        super(Level2State, self).__init__(ee, trackingFacade, graphFacade)

        self.levelConfig = LevelConfig(
            availableCoachMoves=1,
            availableAlleyMoves=1,
            priorPoliceLocations=self.trackingFacade.getAllPoliceLocations(),
            priorKillLocations=self.trackingFacade.priorKills(),
        )

        LevelConfig(availableCoachMoves=3, availableAlleyMoves=2)

    def onEntry(self):
        logging.info("enter level2")
        self.ee.emit(NightAdvanced.id, NightAdvanced(2))
        self.switchToState(
            Hell(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                self.levelConfig,
            )
        )
