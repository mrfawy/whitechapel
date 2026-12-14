import logging

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import ReportJackEscape, ReportJackMove, ReportJackStuck
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import ActorActivated
from whitechapel.env.events.jack_events import JackArrivedHideout, JackHasNoValidMoves
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.transition import Transition

log = logging.getLogger(__name__)


class ReportedEscapeTheNight(EscapeTheNight):
    """A reported Jack's turn (GameMode.reportedJack): Jack is played outside the
    engine, his position unknown, so he reports what the police see: a normal,
    alley or coach move (`ReportJackMove`; a coach is one report for both legs),
    a normal move with his escape declared (`ReportJackEscape`), or that he
    can't move (`ReportJackStuck`, which he says himself). The same events
    follow as for a Jack the engine moves, without a destination; the move
    track and the end of his turn are EscapeTheNight's."""

    def onEntry(self) -> Transition | None:
        log.debug("Jack's turn, reported")
        emit(self.events, ActorActivated(ActorType.jack))
        self.highlight([])  # nowhere: his position is unknown
        return None

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """What a reported Jack can be seen doing this turn."""
        if actor != self.trackingFacade.activeActor():
            return []
        trackingFacade = self.trackingFacade
        commands: list[Command] = [ReportJackMove(MoveKind.normal), ReportJackEscape()]
        if trackingFacade.tokens().canTakeAlley:
            commands.append(ReportJackMove(MoveKind.alley))
        if trackingFacade.tokens().canTakeCoach:
            commands.append(ReportJackMove(MoveKind.coach))
        return commands + [ReportJackStuck()]

    def processCmd(self, command: Command, actor: Actor) -> Transition | None:
        if actor != self.trackingFacade.activeActor():
            raise IllegalCommandError(command, [], f"it is not {actor.actorType.value}'s turn")
        legal = self.getAvailableCommands(actor)
        if command not in legal:
            raise IllegalCommandError(command, legal)
        match command:
            case ReportJackStuck():
                emit(self.events, JackHasNoValidMoves())
                return Transition.jackStuck
            case ReportJackEscape():
                self.move(None, MoveKind.normal)
                emit(self.events, JackArrivedHideout(at=None))
                return Transition.nightOver
            case ReportJackMove(kind=kind):
                for leg in range(2 if kind == MoveKind.coach else 1):  # a coach: one report, both legs
                    self.move(None, kind, secondCoachLeg=leg == 1)
                return self.endTurn()
        return None
