import logging

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.game_status_reason import GameStatusReason
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.state import State

log = logging.getLogger(__name__)


class GameEndState(State):
    """The game is over: whether Jack won, and why. Nothing is legal any more."""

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
        raise IllegalCommandError(cmd, [], "the game is over")

    def onEntry(self) -> None:
        log.info("game over: %s, %s", "Jack won" if self.jackWon else "Jack lost", self.reason.name)
