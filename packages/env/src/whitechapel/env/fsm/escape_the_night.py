import logging

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    JackMove,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    SkipDeclare,
)
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import ActorActivated, MultiSpotActivated
from whitechapel.env.events.jack_events import JackArrivedHideout, JackHasNoValidMoves, JackMoved, MoveAdvanced
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition
from whitechapel.env.fsm.turn_phase import TurnPhase

log = logging.getLogger(__name__)


class EscapeTheNight(NightPhase):
    """Jack's turn, "Escape in the Night" (rulebook pp. 15, 19-20).

    Jack makes one of:
      - a normal move to an adjacent circle, not passing a police-held crossing;
      - an alley (token): to another circle on the perimeter of a block he's on;
      - a coach (token, needs 2 moves left): two legs in one turn, each to an
        adjacent circle, passing police; both circles differ from each other and
        from the start. Modelled as two consecutive decisions.
    After a normal move onto his hideout, Jack decides at once: declare his escape
    (the night ends) or stay silent (his turn ends; the police don't learn
    anything). A special move onto the hideout can't be declared (rulebook pp. 16, 18). Running out
    of moves without declaring loses, right after the last move (p. 18).

    A reported Jack's turn is ReportedEscapeTheNight's.
    """

    def __init__(
        self,
        events: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: Night,
    ):
        super().__init__(events, trackingFacade, graphFacade, night)
        self.coachStart: JackLocation | None = None  # where a coach ride began, until its second leg
        self.declarePending = False  # just made a normal move onto the hideout

    def onEntry(self) -> Transition | None:
        log.debug("Jack's turn")
        emit(self.events, ActorActivated(ActorType.jack))
        commands = self.getAvailableCommands(Actor(actorType=ActorType.jack))
        self.highlight(commands)
        # Jack's turn starts with no legal move: he loses (rulebook p. 15)
        if not commands:
            emit(self.events, JackHasNoValidMoves())
            return Transition.jackStuck
        return None

    def onExit(self):
        emit(self.events, MultiSpotActivated([]))

    def highlight(self, commands: list[Command]):
        spots = list({c.to.id: c.to for c in commands if isinstance(c, JackMove)}.values())
        emit(self.events, MultiSpotActivated(spots))

    def phase(self) -> TurnPhase:
        if self.declarePending:
            return TurnPhase.jackDeclares
        return TurnPhase.jackCoach if self.coachStart is not None else TurnPhase.jackMoves

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """Jack's legal moves. A pure query: never changes the game."""
        if actor != self.trackingFacade.activeActor():
            return []
        if self.declarePending:
            return [DeclareEscape(), SkipDeclare()]
        loc = self.trackingFacade.jackLocation()
        if loc is None:  # no murder yet tonight: Jack isn't on the board
            return []
        if self.coachStart is not None:  # the coach's second leg, the same turn
            return [MoveJackCoach(v) for v in self.graphFacade.coachSecondLegs(loc, self.coachStart)]
        return self.moves(loc)

    def moves(self, loc: JackLocation) -> list[Command]:
        """Jack's moves from loc at the start of his turn: normal moves, then
        alleys, then a coach's first legs, as his tokens allow."""
        trackingFacade, graphFacade = self.trackingFacade, self.graphFacade
        commands: list[Command] = [
            MoveJackNormal(v) for v in graphFacade.normalMoves(loc, trackingFacade.policeLocations())
        ]
        if trackingFacade.tokens().canTakeAlley:
            commands += [MoveJackAlley(v) for v in graphFacade.alleyDestinations(loc)]
        if trackingFacade.tokens().canTakeCoach:
            commands += [MoveJackCoach(v) for v in graphFacade.coachFirstLegs(loc)]
        return commands

    def processCmd(self, command: Command, actor: Actor) -> Transition | None:
        if actor != self.trackingFacade.activeActor():
            raise IllegalCommandError(command, [], f"it is not {actor.actorType.value}'s turn")
        legal = self.getAvailableCommands(actor)
        if command not in legal:
            raise IllegalCommandError(command, legal)

        match command:
            case DeclareEscape():
                self.declarePending = False
                emit(self.events, JackArrivedHideout(at=self.trackingFacade.hideout()))
                return Transition.nightOver
            case SkipDeclare():
                self.declarePending = False
                return self.endTurn()
            case JackMove():
                return self.jackMoves(command, actor)
        return None

    def jackMoves(self, command: JackMove, actor: Actor) -> Transition | None:
        kind = command.kind
        secondCoachLeg = kind == MoveKind.coach and self.coachStart is not None
        firstCoachLeg = kind == MoveKind.coach and not secondCoachLeg
        self.coachStart = self.trackingFacade.jackLocation() if firstCoachLeg else None

        self.move(command.to, kind, secondCoachLeg=secondCoachLeg)

        if firstCoachLeg:  # same turn: the second leg comes next
            self.highlight(self.getAvailableCommands(actor))
            return None
        if kind == MoveKind.normal and command.to == self.trackingFacade.hideout():
            self.declarePending = True  # Jack decides now: declare or stay silent
            self.highlight([])
            return None
        return self.endTurn()

    def move(self, to: JackLocation | None, kind: MoveKind, *, secondCoachLeg: bool = False):
        """Jack moves (to None: a reported Jack, somewhere unknown), and his pawn
        moves one space on the move track. Which leg of a coach ride a coach move
        is, the rules say here, once, for every tracker. The trackers see the move
        before the track advances: the belief tracker reads the moves left after it."""
        emit(self.events, JackMoved(to, kind, secondCoachLeg))
        emit(self.events, MoveAdvanced())

    def endTurn(self) -> Transition:
        if self.trackingFacade.movesLeft() <= 0:
            # square 15 used without declaring escape: Jack loses (rulebook p. 18)
            emit(self.events, JackHasNoValidMoves())
            return Transition.jackStuck
        return Transition.huntingTheMonster
