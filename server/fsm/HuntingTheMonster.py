from commands.PoliceCommands import MovePolice, PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.PoliceEvent import PoliceMoved
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig

import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from events.GameEvent import ActorActivated, ActorType
from events.JackEvent import JackHasNoValidMoves, JackMoved

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig
from collections import deque


class HuntingTheMonster(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(HuntingTheMonster, self).__init__(ee, trackingFacade, graphFacade)
        self.levelConfig = levelConfig  # prepare the scene
        self.movementPlanner = MovementPlanner(self.trackingFacade, self.graphFacade)
        self.queue = deque(
            [
                ActorType.police_1,
                ActorType.police_2,
                ActorType.police_3,
                ActorType.police_4,
                ActorType.police_5,
            ]
        )

        self.ee.on(PoliceMoved.id, self.onPoliceMoved)

    def onPoliceMoved(self, ev: PoliceMoved):
        # activate next actor
        if len(self.queue):
            self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))
        else:
            # if last police moved, go next state
            self.switchToState(
                CluesAndSuspicion(
                    self.ee,
                    self.trackingFacade,
                    self.graphFacade,
                    self.levelConfig,
                )
            )

    def onEntry(self):
        logging.info("Hunting the monster...")
        self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # current police can move to
        self.possibleCommands = []

        actor: Actor = self.trackingFacade.getActiveActor()

        for m in self.movementPlanner.getPossiblePoliceMoves():
            self.possibleCommands.append(
                MovePolice(police=PoliceActor(actorType=actor.actorType), to=m)
            )

        return self.possibleCommands

    def processCmd(self, cmd: Command):
        if isinstance(cmd, MovePolice) and cmd.to.id in [
            l.to.id for l in self.possibleCommands
        ]:
            # now move police
            self.ee.emit(PoliceMoved.id, PoliceMoved(cmd.police, cmd.to))
        else:
            logging.error(
                f"wrong command args {cmd},expecting MovePolice to {self.possibleCommands}, but got{cmd.to}"
            )
