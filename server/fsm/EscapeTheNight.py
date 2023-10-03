import logging
from pymitter import EventEmitter

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig


class EscapeTheNight(FSM):
    def __init__(self, ee: EventEmitter, levelConfig: LevelConfig):
        super(EscapeTheNight, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene

    def onEntry(self):
        logging.info("escape the night...")

    def processCmd(cmd):
        pass
