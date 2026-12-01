import logging

from pymitter import EventEmitter

import fsm.hell as hell
from components.graph.graph_facade import GraphFacade
from components.track.nights import NIGHTS
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import NightAdvanced
from fsm.fsm import FSM
from fsm.game_options import GameOptions
from fsm.level_config import LevelConfig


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
            availableCoachMoves=NIGHTS[3].coachMoves,
            availableAlleyMoves=NIGHTS[3].alleyMoves,
            doubleEvent=NIGHTS[3].doubleEvent,
            priorPoliceLocations=tuple(self.trackingFacade.getAllPoliceLocations()),
            priorKillLocations=tuple(self.trackingFacade.priorKills()),
        )

    def onEntry(self):
        logging.info("enter level4")
        emit(self.ee, NightAdvanced(3))
        return hell.Hell(
            self.ee,
            self.trackingFacade,
            self.graphFacade,
            self.levelConfig,
        )
