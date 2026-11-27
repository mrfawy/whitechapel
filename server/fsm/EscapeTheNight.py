import logging
from typing import List, Optional

from pymitter import EventEmitter

import fsm.HuntingTheMonster as hm
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackAlley, MoveJackCoach, MoveJackNormal
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.GameEvent import ActorActivated, ActorType, MultiSpotActivated
from events.JackEvent import JackHasNoValidMoves, JackMoved, MoveKind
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
    Only a normal move onto the hideout ends the night.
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
        spots = list({c.to.id: c.to for c in cmds}.values())
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(spots))

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        """Jack's legal moves. A pure query: never changes the game (S1)."""
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        tf, gf = self.trackingFacade, self.graphFacade
        tokens = tf.specialMoveTracker
        loc = tf.getJackLoc()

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
        if not any(type(c) is type(cmd) and c.to == cmd.to for c in legal):
            logging.warning(f"illegal command {cmd}, expecting one of {legal}")
            return

        kind = KIND[type(cmd)]
        firstCoachLeg = kind == MoveKind.coach and not self.trackingFacade.specialMoveTracker.coachInProgress
        if firstCoachLeg:
            self.coachStart = self.trackingFacade.getJackLoc()

        self.ee.emit(JackMoved.id, JackMoved(cmd.to, kind))

        if firstCoachLeg:  # same turn: the second leg comes next
            self.highlight(self.getAvailableCommands(actor))
            return None
        if kind == MoveKind.normal and cmd.to == self.trackingFacade.getJackGoal():
            return None  # night (or game) over; GameFSM already moved on
        return hm.HuntingTheMonster(
            self.ee, self.trackingFacade, self.graphFacade, self.levelConfig
        )
