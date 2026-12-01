import logging
import random

from pymitter import EventEmitter

import fsm.hell as hell
from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.track.nights import NIGHTS
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import NightAdvanced
from events.jack_events import JackSelectedHideout
from fsm.game_options import GameOptions
from fsm.level_config import LevelConfig
from fsm.state import State


class Level1State(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super().__init__(ee, trackingFacade, graphFacade)

        self.initialLevelConfig = LevelConfig(
            setupEntered=options.setupEntered,
            jackReported=options.jackReported,
            availableCoachMoves=NIGHTS[0].coachMoves,
            availableAlleyMoves=NIGHTS[0].alleyMoves,
            doubleEvent=NIGHTS[0].doubleEvent,
        )

    def selectHideout(self):
        hideout: JackLocation = random.choice(self.graphFacade.getPossibleHideouts())
        emit(self.ee, JackSelectedHideout(at=hideout))

    def onEntry(self):
        logging.info("enter level1")
        emit(self.ee, NightAdvanced(0))
        if not self.initialLevelConfig.setupEntered:  # entered: the hideout comes with the night's setup
            self.selectHideout()
        return hell.Hell(
            self.ee,
            self.trackingFacade,
            self.graphFacade,
            self.initialLevelConfig,
        )
