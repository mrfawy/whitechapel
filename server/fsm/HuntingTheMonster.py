from commands.PoliceCommands import MovePolice, PoliceActor
from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from components.track.plan.MovementPlanner import MovementPlanner
from events.PoliceEvent import PoliceMoved
from fsm.LevelConfig import LevelConfig

import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command, Noop
from events.GameEvent import ActorActivated, ActorType, MultiCrossingActivated

from fsm.LevelConfig import LevelConfig
from collections import deque

from fsm.State import State

import fsm.CluesAndSuspicion as cl


class HuntingTheMonster(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(HuntingTheMonster, self).__init__(ee, trackingFacade, graphFacade)

        self.id = "HuntingTheMonster"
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

    def refreshActiveCrossings(self):
        activeCrossings = []
        for c in self.getAvailableCommands(self.trackingFacade.getActiveActor()):
            if isinstance(c, MovePolice):
                activeCrossings.append(c.to)

        self.ee.emit(MultiCrossingActivated.id, MultiCrossingActivated(activeCrossings))

    def onEntry(self):
        logging.info("Hunting the monster...")
        self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))
        self.refreshActiveCrossings()

    def onExit(self):
        # deactivate active crossings
        self.ee.emit(MultiCrossingActivated.id, MultiCrossingActivated([]))
        # one instance per round: unregister, or listeners pile up (S9)
        self.ee.off(PoliceMoved.id, self.onPoliceMoved)

    def getAvailableCommands(self, actor: Actor) -> Optional[List[Command]]:
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        # current police can move to
        possibleCommands = []

        actor: Actor = self.trackingFacade.getActiveActor()

        for m in self.movementPlanner.getPossiblePoliceMoves():
            possibleCommands.append(
                MovePolice(police=PoliceActor(actorType=actor.actorType), to=m)
            )

        return possibleCommands

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return
        if isinstance(cmd, MovePolice) and cmd.to.id in [
            l.to.id for l in self.getAvailableCommands(actor)
        ]:
            # now move police
            self.ee.emit(PoliceMoved.id, PoliceMoved(cmd.police, cmd.to))
            self.refreshActiveCrossings()
            # if last police moved, go next state
            if cmd.police.actorType == ActorType.police_5:
                return cl.CluesAndSuspicion(
                    self.ee,
                    self.trackingFacade,
                    self.graphFacade,
                    self.levelConfig,
                )
        else:
            logging.warning(
                f"wrong command args {cmd},expecting {self.getAvailableCommands(actor)}, but got{cmd}"
            )
            super().processCmd(cmd, actor)
