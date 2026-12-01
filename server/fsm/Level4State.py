import logging

from pymitter import EventEmitter

import fsm.Hell as h
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import NightAdvanced
from fsm.FSM import FSM
from fsm.GameOptions import GameOptions
from fsm.LevelConfig import LevelConfig


class Level4State(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super().__init__(ee, trackingFacade, graphFacade)

        self.levelConfig = LevelConfig(
            setupEntered=options.setupEntered,
            jackReported=options.jackReported,
            availableCoachMoves=1,
            availableAlleyMoves=1,
            priorPoliceLocations=self.trackingFacade.getAllPoliceLocations(),
            priorKillLocations=self.trackingFacade.priorKills(),
        )

    def onEntry(self):
        logging.info("enter level4")
        self.ee.emit(NightAdvanced.id, NightAdvanced(3))
        return h.Hell(
            self.ee,
            self.trackingFacade,
            self.graphFacade,
            self.levelConfig,
        )
