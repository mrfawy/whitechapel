import logging
from collections import deque

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import MovePolice
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import ActorActivated, MultiCrossingActivated
from whitechapel.env.events.police_events import PoliceMoved
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition
from whitechapel.env.fsm.turn_phase import TurnPhase

log = logging.getLogger(__name__)


class HuntingTheMonster(NightPhase):
    """Police phase 2, "Hunting the Monster" (rulebook p. 16): the officers move
    one after another (1 to 5), each up to two crossings, or stays put."""

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: Night,
    ):
        super().__init__(ee, trackingFacade, graphFacade, night)
        self.queue = deque(OFFICERS)
        self.officer = Actor(actorType=OFFICERS[0])  # whose turn it is

    def activateNextOfficer(self):
        self.officer = Actor(actorType=self.queue.popleft())
        emit(self.ee, ActorActivated(self.officer.actorType))

    def refreshActiveCrossings(self):
        moves = self.getAvailableCommands(self.officer)
        emit(self.ee, MultiCrossingActivated([c.to for c in moves if isinstance(c, MovePolice)]))

    def onEntry(self) -> None:
        log.debug("hunting the monster")
        self.activateNextOfficer()
        self.refreshActiveCrossings()

    def onExit(self):
        emit(self.ee, MultiCrossingActivated([]))

    def phase(self) -> TurnPhase:
        return TurnPhase.policeMove

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return []
        tf = self.trackingFacade
        at = tf.getPoliceLocation(actor)
        if at is None:
            return []
        moves = self.graphFacade.getPossiblePoliceMoves(at, tf.getAllPoliceLocations())
        return [MovePolice(police=actor, to=c) for c in moves]

    def processCmd(self, cmd: Command, actor: Actor) -> Transition | None:
        legal = self.getAvailableCommands(actor)
        if not isinstance(cmd, MovePolice) or cmd not in legal:
            raise IllegalCommandError(cmd, legal)
        emit(self.ee, PoliceMoved(cmd.police, cmd.to))
        if self.queue:  # the next officer's turn
            self.activateNextOfficer()
        self.refreshActiveCrossings()
        if cmd.police.actorType == OFFICERS[-1]:  # the last officer moved
            return Transition.cluesAndSuspicion
        return None
