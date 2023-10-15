import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from commands.JackCommands import MoveJackNormal
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.GameEvent import ActorActivated, ActorType
from events.JackEvent import JackHasNoValidMoves, JackMoved

from fsm.FSM import FSM
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.LevelConfig import LevelConfig


class EscapeTheNight(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(EscapeTheNight, self).__init__(ee, trackingFacade, graphFacade)
        self.levelConfig = levelConfig  # prepare the scene
        self.movementPlanner = MovementPlanner(self.trackingFacade, self.graphFacade)

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # jack can move to
        self.possibleCommands = []

        # normal moves
        normalTo = self.movementPlanner.getPossibleNormalMoves()
        for l in normalTo:
            self.possibleCommands.append(MoveJackNormal(l))

        # if no moves
        if not self.possibleCommands:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

        return self.possibleCommands

        # todo: can coach to
        # todo: can alley to

    def processCmd(self, cmd: Command):
        if isinstance(cmd, MoveJackNormal) and cmd.to in [
            l.to for l in self.possibleCommands
        ]:
            self.ee.emit(JackMoved.id, JackMoved(cmd.to))
            self.switchToState(
                HuntingTheMonster(
                    self.ee, self.levelConfig, self.trackingFacade, self.graphFacade
                )
            )
        else:
            logging.error(
                f"wrong command args {cmd},expecting MoveJack to {self.possibleCommands}, but got{cmd.to}"
            )
            return self
