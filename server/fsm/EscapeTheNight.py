import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from commands.JackCommands import MoveJack
from components.PoliceTracker import PoliceTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph, JackLocation
from events.GameEvent import ActorActivated, ActorType
from events.JackEvent import JackMoved
import GraphTraversal as gt
import networkx as nx

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig


class EscapeTheNight(FSM):
    def __init__(self, ee: EventEmitter, levelConfig: LevelConfig):
        super(EscapeTheNight, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # jack can move to
        self.possibleMoveLocations = []
        cmds = [MoveJack(l) for l in self.possibleMoveLocations]
        return cmds

        # todo: can coach to
        # todo: can alley to

    def processCmd(self, cmd: MoveJack):
        if not isinstance(cmd, MoveJack):
            logging.error(f"wrong command {cmd},expecting MoveJack")
            return
        if cmd.to not in self.possibleMoveLocations:
            logging.error(
                f"wrong command args {cmd},expecting MoveJack to {self.possibleMoveLocations}, but got{cmd.to}"
            )
            return
        # now move jack
        self.ee.emit(JackMoved.id, JackMoved(cmd.to))
        return EscapeTheNight(self.ee, self.levelConfig)
