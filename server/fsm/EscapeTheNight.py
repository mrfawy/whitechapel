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
        activeSpots = []
        for c in self.getAvailableCommands(self.trackingFacade.getActiveActor()):
            if isinstance(c, MoveJackNormal):
                activeSpots.append(c.to)
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(activeSpots))

    def onExit(self):
        # deactivate spots
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated([]))

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        # jack can move to
        possibleCommands = []

        # normal moves
        normalTo = self.movementPlanner.getPossibleNormalMoves()
        for l in normalTo:
            possibleCommands.append(MoveJackNormal(l))

        # if no moves
        if not possibleCommands:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

        return possibleCommands

        # todo: can coach to
        # todo: can alley to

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
