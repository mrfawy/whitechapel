import logging
from collections import deque

from pymitter import EventEmitter

import fsm.clues_and_suspicion as clues
from commands.command import Command
from commands.police_commands import MovePolice
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import OFFICERS
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import ActorActivated, MultiCrossingActivated
from events.police_events import PoliceMoved
from fsm.illegal_command import IllegalCommand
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
        self.queue = deque(OFFICERS)

        self.ee.on(PoliceMoved.id, self.onPoliceMoved)

    def onPoliceMoved(self, ev: PoliceMoved):
        # activate next actor
        if len(self.queue):
            emit(self.ee, ActorActivated(self.queue.popleft()))

    def refreshActiveCrossings(self):
        activeCrossings = []
        for c in self.getAvailableCommands(self.trackingFacade.getActiveActor()):
            if isinstance(c, MovePolice):
                activeCrossings.append(c.to)

        emit(self.ee, MultiCrossingActivated(activeCrossings))

    def onEntry(self):
        logging.info("Hunting the monster...")
        emit(self.ee, ActorActivated(self.queue.popleft()))
        self.refreshActiveCrossings()

    def onExit(self):
        # deactivate active crossings
        emit(self.ee, MultiCrossingActivated([]))
        # one instance per round: unregister, or listeners pile up (S9)
        self.ee.off(PoliceMoved.id, self.onPoliceMoved)

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return []
        tf = self.trackingFacade
        at = tf.getPoliceLocation(actor)
        if at is None:
            return []
        moves = self.graphFacade.getPossiblePoliceMoves(at, tf.getAllPoliceLocations())
        return [MovePolice(police=actor, to=c) for c in moves]

    def processCmd(self, cmd: Command, actor: Actor):
        legal = self.getAvailableCommands(actor)
        if not isinstance(cmd, MovePolice) or cmd not in legal:
            raise IllegalCommand(cmd, legal)
        emit(self.ee, PoliceMoved(cmd.police, cmd.to))
        self.refreshActiveCrossings()
        if cmd.police.actorType == OFFICERS[-1]:  # the last officer moved
            return clues.CluesAndSuspicion(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                self.levelConfig,
            )
        return None
