import logging
from enum import Enum

from pymitter import EventEmitter

from commands.command import Command, Noop
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.tracking_facade import TrackingFacade
from fsm.state import State


class GameStatusReason(Enum):
    JackHasNoValidMoves = 0
    JackArrested = 1
    JackArrivedHideout = 2


class GameEndState(State):
    def __init__(
        self,
        ee: EventEmitter,
        tf: TrackingFacade,
        gf: GraphFacade,
        jackWon: bool,
        reason: GameStatusReason,
    ):
        super().__init__(ee, tf, gf)
        self.jackWon = jackWon
        self.reason = reason

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        return [Noop()]

    # do nothing
    def processCmd(self, cmd, actor: Actor):
        pass

    def onEntry(self):
        return logging.info(f"game end, jackwon:{self.jackWon},reason:{self.reason}")
