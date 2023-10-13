import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from commands.JackCommands import MoveJackNormal
from components.ActiveActorTracker import ActiveActorTracker
from components.JackTracker import JackTracker
from components.PoliceTracker import PoliceTracker
from events.GameEvent import ActorActivated, ActorType
from events.JackEvent import JackHasNoValidMoves, JackMoved

from fsm.FSM import FSM
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.LevelConfig import LevelConfig


class EscapeTheNight(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        levelConfig: LevelConfig,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(EscapeTheNight, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene
        self.jackTracker = jackTracker
        self.policeTracker = policeTracker
        self.activeActorTracker = activeActorTracker

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # jack can move to
        self.possibleCommands = []

        # normal moves
        normalTo = self.jackTracker.getPossibleNormalMoves(
            self.jackTracker.jackLoc, self.policeTracker
        )
        for l in normalTo:
            self.possibleCommands.append(MoveJackNormal(l))

        # if no moves
        if not self.possibleCommands:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

        return self.possibleCommands

        # todo: can coach to
        # todo: can alley to

    def processCmd(self, cmd: Command):
        isValid = False
        if isinstance(cmd, MoveJackNormal) and cmd.to.id in [
            l.to.id for l in self.possibleCommands
        ]:
            self.ee.emit(JackMoved.id, JackMoved(cmd.to))
            return HuntingTheMonster(
                self.ee,
                self.levelConfig,
                self.jackTracker,
                self.policeTracker,
                self.activeActorTracker,
            )
        else:
            logging.error(
                f"wrong command args {cmd},expecting MoveJack to {self.possibleCommands}, but got{cmd.to}"
            )
            return self
