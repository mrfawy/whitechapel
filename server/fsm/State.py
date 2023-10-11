from typing import List, Optional
from pymitter import EventEmitter

from commands.Command import Command


class State:
    def __init__(self, ee: EventEmitter):
        self.ee = ee

    def processCmd(self, cmd):
        raise ValueError(f"unsuppported cmd:{cmd}")

    def onEntry(self):
        pass

    def onExit(self):
        pass

    def getAvailableCommands(self) -> Optional[List[Command]]:
        return []
