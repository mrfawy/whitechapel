import logging

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.state import State
from whitechapel.env.fsm.turn_phase import TurnPhase

log = logging.getLogger(__name__)


class GameEndState(State):
    """The game is over, and how (`end`). Nothing is legal any more."""

    def __init__(self, events: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade, end: GameEnd):
        super().__init__(events, trackingFacade, graphFacade)
        self.end = end

    def phase(self) -> TurnPhase:
        return TurnPhase.over

    def processCmd(self, command: Command, actor: Actor):
        raise IllegalCommandError(command, [], "the game is over")

    def onEntry(self) -> None:
        log.info("game over: %s, %s", "Jack won" if self.end.jackWon else "Jack lost", self.end.value)
