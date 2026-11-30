import logging
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import NightAdvanced
from events.JackEvent import JackSelectedHideout
from fsm.FSM import FSM
from fsm.GameOptions import GameOptions
from fsm.LevelConfig import LevelConfig

import random

import fsm.Hell as h
from fsm.State import State


class Level1State(State):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super(Level1State, self).__init__(ee, trackingFacade, graphFacade)

        self.initialLevelConfig = LevelConfig(
            setupEntered=options.setupEntered,
            jackReported=options.jackReported,
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def selectHideout(self):
        hideout: JackLocation = random.choice(self.graphFacade.getPossibleHideouts())
        self.ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=hideout))

    def onEntry(self):
        logging.info("enter level1")
        self.ee.emit(NightAdvanced.id, NightAdvanced(0))
        if not self.initialLevelConfig.setupEntered:  # entered: the hideout comes with the night's setup
            self.selectHideout()
        return h.Hell(
            self.ee,
            self.trackingFacade,
            self.graphFacade,
            self.initialLevelConfig,
        )
