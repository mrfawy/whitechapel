import logging

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    JackMove,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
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
from whitechapel.env.fsm.level_config import LevelConfig
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition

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
    anything). A special move onto the hideout can't be declared (G6). Running out
    of moves without declaring loses, right after the last move (p. 18).

    A reported Jack (`GameOptions.jackReported`: played outside the engine, his
    position unknown) instead reports what the police see: a normal, alley or
    coach move (`ReportJackMove`; a coach is one report for both legs), a normal
    move with his escape declared (`ReportJackEscape`), or that he can't move
    (`ReportJackStuck`). The same events follow, without a destination.
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super().__init__(ee, trackingFacade, graphFacade, levelConfig)
        self.coachStart: JackLocation | None = None  # where a coach ride began, until its second leg
        self.declarePending = False  # just made a normal move onto the hideout

    def onEntry(self) -> Transition | None:
        log.debug("Jack's turn")
        emit(self.ee, ActorActivated(ActorType.jack))
        cmds = self.getAvailableCommands(Actor(actorType=ActorType.jack))
        self.highlight(cmds)
        # Jack's turn starts with no legal move: he loses (rulebook p. 15); a
        # reported Jack says so himself (ReportJackStuck)
        if not cmds and not self.levelConfig.options.jackReported:
            emit(self.ee, JackHasNoValidMoves())
            return Transition.jackStuck
        return None

    def onExit(self):
        emit(self.ee, MultiSpotActivated([]))

    def highlight(self, cmds: list[Command]):
        spots = list({c.to.id: c.to for c in cmds if isinstance(c, JackMove)}.values())
        emit(self.ee, MultiSpotActivated(spots))

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """Jack's legal moves. A pure query: never changes the game (S1)."""
        if actor != self.trackingFacade.getActiveActor():
            return []
        if self.levelConfig.options.jackReported:
            return self.reports()
        if self.declarePending:
            return [DeclareEscape(), SkipDeclare()]
        loc = self.trackingFacade.getJackLoc()
        if loc is None:  # no murder yet tonight: Jack isn't on the board
            return []
        if self.coachStart is not None:  # the coach's second leg, the same turn
            return [MoveJackCoach(v) for v in self.graphFacade.coachSecondLegs(loc, self.coachStart)]
        return self.moves(loc)

    def moves(self, loc: JackLocation) -> list[Command]:
        """Jack's moves from loc at the start of his turn: normal moves, then
        alleys, then a coach's first legs, as his tokens allow."""
        tf, gf = self.trackingFacade, self.graphFacade
        cmds: list[Command] = [MoveJackNormal(v) for v in gf.getPossibleNormalMoves(loc, tf.getAllPoliceLocations())]
        if tf.tokens().canTakeAlley:
            cmds += [MoveJackAlley(v) for v in gf.getAlleyDestinations(loc)]
        if tf.tokens().canTakeCoach:
            cmds += [MoveJackCoach(v) for v in gf.coachFirstLegs(loc)]
        return cmds

    def reports(self) -> list[Command]:
        """What a reported Jack can be seen doing this turn."""
        tf = self.trackingFacade
        cmds: list[Command] = [ReportJackMove(MoveKind.normal), ReportJackEscape()]
        if tf.tokens().canTakeAlley:
            cmds.append(ReportJackMove(MoveKind.alley))
        if tf.tokens().canTakeCoach:
            cmds.append(ReportJackMove(MoveKind.coach))
        return cmds + [ReportJackStuck()]

    def processReport(self, cmd: Command) -> Transition | None:
        legal = self.reports()
        if cmd not in legal:
            raise IllegalCommandError(cmd, legal)
        match cmd:
            case ReportJackStuck():
                emit(self.ee, JackHasNoValidMoves())
                return Transition.jackStuck
            case ReportJackEscape():
                self.move(None, MoveKind.normal)
                emit(self.ee, JackArrivedHideout(at=None))
                return Transition.nightOver
            case ReportJackMove(kind=kind):
                for leg in range(2 if kind == MoveKind.coach else 1):  # a coach: one report, both legs
                    self.move(None, kind, secondCoachLeg=leg == 1)
                return self.endTurn()
        return None

    def processCmd(self, cmd: Command, actor: Actor) -> Transition | None:
        if actor != self.trackingFacade.getActiveActor():
            raise IllegalCommandError(cmd, [], f"it is not {actor.actorType.value}'s turn")
        if self.levelConfig.options.jackReported:
            return self.processReport(cmd)
        legal = self.getAvailableCommands(actor)
        if cmd not in legal:
            raise IllegalCommandError(cmd, legal)

        match cmd:
            case DeclareEscape():
                self.declarePending = False
                emit(self.ee, JackArrivedHideout(at=self.trackingFacade.getJackGoal()))
                return Transition.nightOver
            case SkipDeclare():
                self.declarePending = False
                return self.endTurn()
            case JackMove():
                return self.jackMoves(cmd, actor)
        return None

    def jackMoves(self, cmd: JackMove, actor: Actor) -> Transition | None:
        kind = cmd.kind
        secondCoachLeg = kind == MoveKind.coach and self.coachStart is not None
        firstCoachLeg = kind == MoveKind.coach and not secondCoachLeg
        self.coachStart = self.trackingFacade.getJackLoc() if firstCoachLeg else None

        self.move(cmd.to, kind, secondCoachLeg=secondCoachLeg)

        if firstCoachLeg:  # same turn: the second leg comes next
            self.highlight(self.getAvailableCommands(actor))
            return None
        if kind == MoveKind.normal and cmd.to == self.trackingFacade.getJackGoal():
            self.declarePending = True  # Jack decides now: declare or stay silent
            self.highlight([])
            return None
        return self.endTurn()

    def move(self, to: JackLocation | None, kind: MoveKind, *, secondCoachLeg: bool = False):
        """Jack moves (to None: a reported Jack, somewhere unknown), and his pawn
        moves one space on the move track. Which leg of a coach ride a coach move
        is, the rules say here, once, for every tracker. The trackers see the move
        before the track advances: the belief tracker reads the moves left after it."""
        emit(self.ee, JackMoved(to, kind, secondCoachLeg))
        emit(self.ee, MoveAdvanced())

    def endTurn(self) -> Transition:
        if self.trackingFacade.movesLeft() <= 0:
            # square 15 used without declaring escape: Jack loses (rulebook p. 18)
            emit(self.ee, JackHasNoValidMoves())
            return Transition.jackStuck
        return Transition.huntingTheMonster
