import logging
from pymitter import EventEmitter
from commands.GameCommands import DummyHell
from components.JackGraph import JackGraph, JackLocation
from components.PoliceGraph import PoliceGraph
from events.JackEvent import JackSelectedHideout
from fsm.FSM import FSM
from fsm.Hell import Hell
from fsm.LevelConfig import LevelConfig

import random


class Level1State(FSM):
    def __init__(self, ee: EventEmitter, gJack: JackGraph, gPolice: PoliceGraph):
        super(Level1State, self).__init__(ee)

        self.gJack = gJack
        self.gPolice = gPolice

        self.initialLevelConfig = LevelConfig(
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def selectHideout(self):
        hideout: JackLocation = self.gJack.populateJackLoc(
            random.choice(self.gJack.getPossibleHideouts())
        )
        self.ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=hideout))

    def onEntry(self):
        logging.info("enter level1")
        self.selectHideout()
        self.switchToState(
            Hell(self.ee, self.initialLevelConfig, self.gJack, self.gPolice)
        )
        self.processCmd(DummyHell())
