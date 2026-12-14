import logging
from collections import deque

from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import ActorActivated, MultiSpotActivated
from whitechapel.env.events.jack_events import ClueFound, EmptyFound, JackArrested
from whitechapel.env.events.police_events import ArrestFailed
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.transition import Transition
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.fsm.witness import Witness

log = logging.getLogger(__name__)


class CluesAndSuspicion(NightPhase):
    """Police phase 3, "Clues and Suspicion" (rulebook p. 17).

    Officers act one after another (1 to 5). Each does exactly ONE action:
      - arrest(X): name one adjacent spot. Jack there -> arrested; otherwise the
        officer's action ends.
      - search(X): inspect one adjacent spot. A clue ends the action; if it's empty,
        the officer must go on with search(Y) on another adjacent spot not yet
        inspected (arresting is no longer possible), until a clue is found or none
        are left.
    An officer with no adjacent spots has nothing to decide and is skipped.

    What each finds, the `witness` tells: the engine from Jack's trail, or, with
    a reported Jack, the command's own result as told at the board (witness.py).
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: Night,
        witness: Witness,
    ):
        super().__init__(ee, trackingFacade, graphFacade, night)
        self.witness = witness
        self.queue = deque(OFFICERS)
        self.searched: list[JackLocation] = []  # inspected (empty) by this officer
        self.searching = False  # committed to searching: arrest no longer allowed

    def onEntry(self) -> Transition | None:
        log.debug("clues and suspicion")
        return self.nextOfficer()

    def onExit(self):
        emit(self.ee, MultiSpotActivated([]))

    def adjacentSpots(self) -> list[JackLocation]:
        officer = self.trackingFacade.getActiveActor()
        loc = self.trackingFacade.getPoliceLocation(officer) if officer else None
        return self.graphFacade.adjSpots(loc) if loc else []

    def choosableSpots(self) -> list[JackLocation]:
        return [s for s in self.adjacentSpots() if s not in self.searched]

    def phase(self) -> TurnPhase:
        return TurnPhase.policeSearching if self.searching else TurnPhase.policeClues

    def searchedSpots(self) -> list[JackLocation]:
        return list(self.searched)

    def nextOfficer(self) -> Transition | None:
        """Activate the next officer who has something to decide, or end the phase."""
        while self.queue:
            emit(self.ee, ActorActivated(self.queue.popleft()))
            self.searched, self.searching = [], False
            if self.adjacentSpots():
                emit(self.ee, MultiSpotActivated(self.choosableSpots()))
                return None
        return Transition.escapeTheNight

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return []
        spots = self.choosableSpots()
        cmds: list[Command] = [PoliceSearch(police=actor, at=s) for s in spots]
        if not self.searching:
            cmds += [PoliceArrest(police=actor, at=s) for s in spots]
        return cmds

    def processCmd(self, cmd: Command, actor: Actor) -> Transition | None:
        legal = self.getAvailableCommands(actor)
        if not isinstance(cmd, (PoliceSearch, PoliceArrest)) or cmd not in legal:
            raise IllegalCommandError(cmd, legal)

        found = self.witness.found(cmd)
        if found is None:
            raise IllegalCommandError(cmd, legal, "it needs its result: Jack is reported, so the engine can't tell")
        if isinstance(cmd, PoliceArrest):
            return self.arrest(cmd, caught=found)
        return self.search(cmd, clue=found)

    def arrest(self, cmd: PoliceArrest, *, caught: bool) -> Transition | None:
        """Jack arrested ends the game; otherwise the officer's action ends."""
        if caught:
            emit(self.ee, JackArrested())
            return Transition.jackArrested
        emit(self.ee, ArrestFailed(cmd.police, cmd.at))
        return self.nextOfficer()

    def search(self, cmd: PoliceSearch, *, clue: bool) -> Transition | None:
        """A clue ends the officer's action; an empty spot commits them to searching on."""
        if clue:
            emit(self.ee, ClueFound(cmd.at))
            return self.nextOfficer()
        emit(self.ee, EmptyFound(cmd.at))
        self.searched.append(cmd.at)
        self.searching = True
        if self.choosableSpots():
            emit(self.ee, MultiSpotActivated(self.choosableSpots()))
            return None
        return self.nextOfficer()
