import logging
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import NightAdvanced
from fsm.GameOptions import GameOptions
from fsm.LevelConfig import LevelConfig

from fsm.FSM import FSM

import fsm.Hell as h


class Level2State(FSM):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super(Level2State, self).__init__(ee, trackingFacade, graphFacade)

        self.levelConfig = LevelConfig(
            setupEntered=options.setupEntered,
            jackReported=options.jackReported,
            availableCoachMoves=2,
            availableAlleyMoves=2,
            priorPoliceLocations=self.trackingFacade.getAllPoliceLocations(),
            priorKillLocations=self.trackingFacade.priorKills(),
        )


    def onEntry(self):
        logging.info("enter level2")
        self.ee.emit(NightAdvanced.id, NightAdvanced(1))
        return h.Hell(
            self.ee,
            self.trackingFacade,
            self.graphFacade,
            self.levelConfig,
        )
