import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackNormal
from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.GameEvent import ActorActivated, ActorType, MultiSpotActivated
from events.JackEvent import JackHasNoValidMoves, JackMoved

import fsm.HuntingTheMonster as hm
from fsm.LevelConfig import LevelConfig
from fsm.State import State


class EscapeTheNight(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(EscapeTheNight, self).__init__(ee, trackingFacade, graphFacade)

        self.id = "EscapeTheNight"
        self.levelConfig = levelConfig  # prepare the scene
        self.movementPlanner = MovementPlanner(self.trackingFacade, self.graphFacade)

    def onEntry(self):
        logging.info("escape the night...")
        self.ee.emit(ActorActivated.id, ActorActivated(ActorType.jack))
        activeSpots = [
            c.to
            for c in self.getAvailableCommands(self.trackingFacade.getActiveActor())
            if isinstance(c, MoveJackNormal)
        ]
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(activeSpots))
        # Jack's turn starts with no legal move: he loses (rulebook p. 15)
        if not activeSpots:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

    def onExit(self):
        # deactivate spots
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated([]))

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        """Jack's legal moves. A pure query: never changes the game (S1)."""
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        return [MoveJackNormal(l) for l in self.movementPlanner.getPossibleNormalMoves()]

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return
        if isinstance(cmd, MoveJackNormal) and cmd.to in [
            l.to for l in self.getAvailableCommands(actor)
        ]:
            self.ee.emit(JackMoved.id, JackMoved(cmd.to))
            if cmd.to != self.trackingFacade.getJackGoal():
                return hm.HuntingTheMonster(
                    self.ee, self.trackingFacade, self.graphFacade, self.levelConfig
                )
        else:
            logging.warning(
                f"wrong command {cmd},expecting MoveJack to {[c.to for c in self.getAvailableCommands(actor)]}"
            )
            super().processCmd(cmd, actor)
