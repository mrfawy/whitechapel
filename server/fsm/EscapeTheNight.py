import logging
from typing import List, Optional

from pymitter import EventEmitter

import fsm.HuntingTheMonster as hm
from commands.Command import Command, Noop
from commands.JackCommands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    SkipDeclare,
)
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.GameEvent import ActorActivated, ActorType, MultiSpotActivated
from events.JackEvent import JackArrivedHideout, JackHasNoValidMoves, JackMoved, MoveKind
from fsm.LevelConfig import LevelConfig
from fsm.State import State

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
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(EscapeTheNight, self).__init__(ee, trackingFacade, graphFacade)
        self.id = "EscapeTheNight"
        self.levelConfig = levelConfig
        self.movementPlanner = MovementPlanner(self.trackingFacade, self.graphFacade)
        self.coachStart: Optional[JackLocation] = None
        self.declarePending = False  # just made a normal move onto the hideout

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))
        cmds = self.getAvailableCommands(self.trackingFacade.getActiveActor())
        self.highlight(cmds)
        # Jack's turn starts with no legal move: he loses (rulebook p. 15)
        if not cmds:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

    def onExit(self):
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated([]))

    def highlight(self, cmds: List[Command]):
        spots = list({c.to.id: c.to for c in cmds if hasattr(c, "to")}.values())
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(spots))

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        """Jack's legal moves. A pure query: never changes the game (S1)."""
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        tf, gf = self.trackingFacade, self.graphFacade
        tokens = tf.specialMoveTracker
        loc = tf.getJackLoc()

        if self.declarePending:
            return [DeclareEscape(), SkipDeclare()]

        if tokens.coachInProgress:  # second coach leg
            return [
                MoveJackCoach(v)
                for v in gf.getAdjSpots(loc)
                if v != self.coachStart
            ]

        cmds: List[Command] = [
            MoveJackNormal(l) for l in self.movementPlanner.getPossibleNormalMoves()
        ]
        if tokens.alleyLeft > 0:
            cmds += [MoveJackAlley(l) for l in gf.getAlleyDestinations(loc)]
        if tokens.coachLeft > 0 and tf.moveTracker.getMovesLeft() >= 2:
            cmds += [
                MoveJackCoach(v)
                for v in gf.getAdjSpots(loc)
                if any(w != loc for w in gf.getAdjSpots(v))  # a second leg exists
            ]
        return cmds

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return
        legal = self.getAvailableCommands(actor)
        if not any(
            type(c) is type(cmd) and getattr(c, "to", None) == getattr(cmd, "to", None)
            for c in legal
        ):
            logging.warning(f"illegal command {cmd}, expecting one of {legal}")
            return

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

    def endTurn(self) -> Optional[State]:
        if self.trackingFacade.moveTracker.getMovesLeft() <= 0:
            # square 15 used without declaring escape: Jack loses (rulebook p. 18)
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
            return None
        return hm.HuntingTheMonster(
            self.ee, self.trackingFacade, self.graphFacade, self.levelConfig
        )
