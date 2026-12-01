import logging

from pymitter import EventEmitter

from commands.command import Command
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.tracking_facade import TrackingFacade
from fsm.game_status_reason import GameStatusReason
from fsm.illegal_command import IllegalCommand
from fsm.state import State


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

    def processCmd(self, cmd: Command, actor: Actor):
        raise IllegalCommand(cmd, [], "the game is over")

    def onEntry(self):
        return logging.info(f"game end, jackwon:{self.jackWon},reason:{self.reason}")
