import logging
from collections import deque

from pymitter import EventEmitter

import fsm.clues_and_suspicion as clues
from commands.command import Command, Noop
from commands.police_commands import MovePolice, PoliceActor
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.plan.movement_planner import MovementPlanner
from components.track.tracking_facade import TrackingFacade
from events.game_events import ActorActivated, MultiCrossingActivated
from events.police_events import PoliceMoved
from fsm.level_config import LevelConfig
from fsm.state import State


class HuntingTheMonster(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super().__init__(ee, trackingFacade, graphFacade)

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

    def getAvailableCommands(self, actor: Actor) -> list[Command] | None:
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        # current police can move to
        possibleCommands = []

        actor: Actor = self.trackingFacade.getActiveActor()

        for m in self.movementPlanner.getPossiblePoliceMoves():
            possibleCommands.append(MovePolice(police=PoliceActor(actorType=actor.actorType), to=m))

        return possibleCommands

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return None
        legal = self.getAvailableCommands(actor) or []
        if isinstance(cmd, MovePolice) and any(
            cmd.police.actorType == m.police.actorType and cmd.to.id == m.to.id for m in legal
        ):
            # now move police
            self.ee.emit(PoliceMoved.id, PoliceMoved(cmd.police, cmd.to))
            self.refreshActiveCrossings()
            # if last police moved, go next state
            if cmd.police.actorType == ActorType.police_5:
                return clues.CluesAndSuspicion(
                    self.ee,
                    self.trackingFacade,
                    self.graphFacade,
                    self.levelConfig,
                )
        else:
            logging.warning(f"wrong command args {cmd},expecting {self.getAvailableCommands(actor)}, but got{cmd}")
            super().processCmd(cmd, actor)
        return None
