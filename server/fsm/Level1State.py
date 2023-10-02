import logging
from pymitter import EventEmitter
from fsm.GameFSM import FSM, LevelConfig


class Level1State(FSM):
    def __init__(self, ee: EventEmitter):
        super(Level1State, self).__init__(ee)
        self.initialLevelConfig = LevelConfig(
            availableCoachMoves=3, availableAlleyMoves=2
        )

    def onEntry(self):
        logging.info("enter level1")
        self.switchToState(Hell(self.ee, self.initialLevelConfig))
        self.processCmd(DummyHell())
