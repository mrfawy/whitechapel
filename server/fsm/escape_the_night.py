import logging

from pymitter import EventEmitter

import fsm.hunting_the_monster as hunting
from commands.command import Command, Noop
from commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
    SkipDeclare,
)
from components.graph.graph_facade import GraphFacade
from components.graph.jack_location import JackLocation
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.move_kind import MoveKind
from components.track.plan.movement_planner import MovementPlanner
from components.track.tracking_facade import TrackingFacade
from events.game_events import ActorActivated, MultiSpotActivated
from events.jack_events import JackArrivedHideout, JackHasNoValidMoves, JackMoved
from fsm.level_config import LevelConfig
from fsm.state import State

KIND = {MoveJackNormal: MoveKind.normal, MoveJackAlley: MoveKind.alley, MoveJackCoach: MoveKind.coach}


class EscapeTheNight(State):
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

    A reported Jack (`LevelConfig.jackReported`: played outside the engine, his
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
        super().__init__(ee, trackingFacade, graphFacade)
        self.id = "EscapeTheNight"
        self.levelConfig = levelConfig
        self.movementPlanner = MovementPlanner(self.trackingFacade, self.graphFacade)
        self.coachStart: JackLocation | None = None
        self.declarePending = False  # just made a normal move onto the hideout

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))
        cmds = self.getAvailableCommands(self.trackingFacade.getActiveActor())
        self.highlight(cmds)
        # Jack's turn starts with no legal move: he loses (rulebook p. 15); a
        # reported Jack says so himself (ReportJackStuck)
        if not cmds and not self.levelConfig.jackReported:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

    def onExit(self):
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated([]))

    def highlight(self, cmds: list[Command]):
        spots = list({c.to.id: c.to for c in cmds if hasattr(c, "to")}.values())
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(spots))

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """Jack's legal moves. A pure query: never changes the game (S1)."""
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        if self.levelConfig.jackReported:
            return self.reports()
        tf, gf = self.trackingFacade, self.graphFacade
        tokens = tf.specialMoveTracker
        loc = tf.getJackLoc()

        if self.declarePending:
            return [DeclareEscape(), SkipDeclare()]

        if tokens.coachInProgress:  # second coach leg
            return [MoveJackCoach(v) for v in gf.getAdjSpots(loc) if v != self.coachStart]

        cmds: list[Command] = [MoveJackNormal(spot) for spot in self.movementPlanner.getPossibleNormalMoves()]
        if tokens.alleyLeft > 0:
            cmds += [MoveJackAlley(spot) for spot in gf.getAlleyDestinations(loc)]
        if tokens.coachLeft > 0 and tf.moveTracker.getMovesLeft() >= 2:
            cmds += [
                MoveJackCoach(v)
                for v in gf.getAdjSpots(loc)
                if any(w != loc for w in gf.getAdjSpots(v))  # a second leg exists
            ]
        return cmds

    def reports(self) -> list[Command]:
        """What a reported Jack can be seen doing this turn."""
        tf = self.trackingFacade
        tokens, movesLeft = tf.specialMoveTracker, tf.moveTracker.getMovesLeft()
        cmds: list[Command] = [ReportJackMove(MoveKind.normal), ReportJackEscape()]
        if tokens.alleyLeft > 0:
            cmds.append(ReportJackMove(MoveKind.alley))
        if tokens.coachLeft > 0 and movesLeft >= 2:
            cmds.append(ReportJackMove(MoveKind.coach))
        return cmds + [ReportJackStuck()]

    def processReport(self, cmd: Command) -> State | None:
        legal = self.reports()
        if not any(type(c) is type(cmd) and getattr(c, "kind", None) == getattr(cmd, "kind", None) for c in legal):
            logging.warning(f"illegal report {cmd}, expecting one of {legal}")
            return None
        if isinstance(cmd, ReportJackStuck):
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
            return None
        if isinstance(cmd, ReportJackEscape):
            self.ee.emit(JackMoved.id, JackMoved(None, MoveKind.normal))
            self.ee.emit(JackArrivedHideout.id, JackArrivedHideout(at=None))
            return None  # night (or game) over; GameFSM already moved on
        legs = 2 if cmd.kind == MoveKind.coach else 1
        for _ in range(legs):
            self.ee.emit(JackMoved.id, JackMoved(None, cmd.kind))
        return self.endTurn()

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return None
        if self.levelConfig.jackReported:
            return self.processReport(cmd)
        legal = self.getAvailableCommands(actor)
        if not any(type(c) is type(cmd) and getattr(c, "to", None) == getattr(cmd, "to", None) for c in legal):
            logging.warning(f"illegal command {cmd}, expecting one of {legal}")
            return None

        if isinstance(cmd, DeclareEscape):
            self.declarePending = False
            self.ee.emit(
                JackArrivedHideout.id,
                JackArrivedHideout(at=self.trackingFacade.getJackGoal()),
            )
            return None  # night (or game) over; GameFSM already moved on
        if isinstance(cmd, SkipDeclare):
            self.declarePending = False
            return self.endTurn()

        kind = KIND[type(cmd)]
        firstCoachLeg = kind == MoveKind.coach and not self.trackingFacade.specialMoveTracker.coachInProgress
        if firstCoachLeg:
            self.coachStart = self.trackingFacade.getJackLoc()

        self.ee.emit(JackMoved.id, JackMoved(cmd.to, kind))

        if firstCoachLeg:  # same turn: the second leg comes next
            self.highlight(self.getAvailableCommands(actor))
            return None
        if kind == MoveKind.normal and cmd.to == self.trackingFacade.getJackGoal():
            self.declarePending = True  # Jack decides now: declare or stay silent
            self.highlight([])
            return None
        return self.endTurn()

    def endTurn(self) -> State | None:
        if self.trackingFacade.moveTracker.getMovesLeft() <= 0:
            # square 15 used without declaring escape: Jack loses (rulebook p. 18)
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
            return None
        return hunting.HuntingTheMonster(self.ee, self.trackingFacade, self.graphFacade, self.levelConfig)
