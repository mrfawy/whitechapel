import logging
from pymitter import EventEmitter
from commands.GameCommands import DummyHell
from components.ActiveActorTracker import ActiveActorTracker
from components.JackTracker import JackTracker
from components.PoliceTracker import PoliceTracker
from components.graph.JackGraph import JackGraph, JackLocation
from components.graph.PoliceGraph import PoliceGraph
from events.JackEvent import JackSelectedHideout
from fsm.FSM import FSM
from fsm.Hell import Hell
from fsm.LevelConfig import LevelConfig

import random


class Level1State(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(Level1State, self).__init__(ee)

        self.jackTracker = jackTracker
        self.policeTracker = policeTracker
        self.activeActorTracker = activeActorTracker

        self.initialLevelConfig = LevelConfig(
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def selectHideout(self):
        hideout: JackLocation = random.choice(
            self.jackTracker.gJack.getPossibleHideouts()
        )
        self.ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=hideout))

    def onEntry(self):
        logging.info("enter level1")
        self.selectHideout()
        self.switchToState(
            Hell(
                self.ee,
                self.initialLevelConfig,
                self.jackTracker,
                self.policeTracker,
                self.activeActorTracker,
            )
        )
        self.processCmd(DummyHell())
