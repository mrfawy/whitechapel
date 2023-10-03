import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig


class EscapeTheNight(FSM):
    def __init__(self, ee: EventEmitter, levelConfig: LevelConfig):
        super(EscapeTheNight, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene

    def onEntry(self):
        logging.info("escape the night...")

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # can move to

        return super().getAvailableCommands()

        # todo: can coach to
        # todo: can alley to

    def processCmd(cmd):
        pass
