import logging
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import NightAdvanced
from events.JackEvent import JackSelectedHideout
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig

import random


class Level1State(FSM):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        super(Level1State, self).__init__(ee, trackingFacade, graphFacade)

        self.initialLevelConfig = LevelConfig(
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def selectHideout(self):
        hideout: JackLocation = random.choice(self.graphFacade.getPossibleHideouts())
        self.ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=hideout))

    def onEntry(self):
        logging.info("enter level1")
        self.ee.emit(NightAdvanced.id, NightAdvanced(1))
        self.selectHideout()
        self.switchToState(
            Hell(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                self.initialLevelConfig,
            )
        )


from fsm.Hell import Hell
