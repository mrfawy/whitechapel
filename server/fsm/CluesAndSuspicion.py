import logging
from collections import deque
from typing import List, Optional

from pymitter import EventEmitter

import fsm.EscapeTheNight as es
from commands.Command import Command, Noop
from commands.PoliceCommands import PoliceActor, PoliceArrest, PoliceSearch
from components.graph.GraphFacade import GraphFacade
from components.graph.JackLocation import JackLocation
from components.track.Actor import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorActivated, ActorType, MultiSpotActivated
from events.JackEvent import ClueFound, EmptyFound, JackArrested
from events.PoliceEvent import ArrestFailed
from fsm.LevelConfig import LevelConfig
from fsm.State import State


class CluesAndSuspicion(State):
    """Police phase 3, "Clues and Suspicion" (rulebook p. 17).

    Officers act one after another (1 to 5). Each does exactly ONE action:
      - arrest(X): name one adjacent spot. Jack there -> arrested; otherwise the
        officer's action ends.
      - search(X): inspect one adjacent spot. A clue ends the action; if it's empty,
        the officer must go on with search(Y) on another adjacent spot not yet
        inspected (arresting is no longer possible), until a clue is found or none
        are left.
    An officer with no adjacent spots has nothing to decide and is skipped.

    With a reported Jack (`LevelConfig.jackReported`) the engine doesn't know his
    trail, so each search and arrest carries its result, as told at the board
    (`PoliceSearch.clue`, `PoliceArrest.arrested`).
    """

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(CluesAndSuspicion, self).__init__(ee, trackingFacade, graphFacade)
        self.id = "CluesAndSuspicion"
        self.levelConfig = levelConfig
        self.queue = deque(
            [
                ActorType.police_1,
                ActorType.police_2,
                ActorType.police_3,
                ActorType.police_4,
                ActorType.police_5,
            ]
        )
        self.searched: List[JackLocation] = []  # inspected (empty) by this officer
        self.searching = False  # committed to searching: arrest no longer allowed

    def onEntry(self):
        logging.info("CluesAndSuspicion...")
        return self.nextOfficer()

    def onExit(self):
        self.ee.emit(MultiSpotActivated.id, MultiSpotActivated([]))

    def adjacentSpots(self) -> List[JackLocation]:
        loc = self.trackingFacade.getPoliceLocation(self.trackingFacade.getActiveActor())
        return self.graphFacade.adjSpots(loc) if loc else []

    def choosableSpots(self) -> List[JackLocation]:
        return [s for s in self.adjacentSpots() if s not in self.searched]

    def nextOfficer(self) -> Optional[State]:
        """Activate the next officer who has something to decide, or end the phase."""
        while self.queue:
            self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))
            self.searched, self.searching = [], False
            if self.adjacentSpots():
                self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(self.choosableSpots()))
                return None
        return es.EscapeTheNight(
            self.ee, self.trackingFacade, self.graphFacade, self.levelConfig
        )

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        police = PoliceActor(actorType=actor.actorType)
        spots = self.choosableSpots()
        cmds: List[Command] = [PoliceSearch(police=police, at=s) for s in spots]
        if not self.searching:
            cmds += [PoliceArrest(police=police, at=s) for s in spots]
        return cmds

    def isLegal(self, cmd: Command, actor: Actor) -> bool:
        return any(
            type(c) is type(cmd) and c.at == cmd.at
            for c in self.getAvailableCommands(actor)
            if not isinstance(c, Noop)
        )

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return
        if not self.isLegal(cmd, actor):
            logging.warning(
                f"illegal command {cmd} for {actor.actorType}, "
                f"expecting one of {self.getAvailableCommands(actor)}"
            )
            return

        reported = self.levelConfig.jackReported
        if reported and getattr(cmd, "clue" if isinstance(cmd, PoliceSearch) else "arrested") is None:
            logging.warning(f"{cmd} needs its result: Jack is reported, so the engine can't tell")
            return
        if isinstance(cmd, PoliceArrest):
            if (cmd.arrested if reported else self.trackingFacade.getJackLoc() == cmd.at):
                self.ee.emit(JackArrested.id, JackArrested())
                return
            self.ee.emit(ArrestFailed.id, ArrestFailed(cmd.police, cmd.at))
            return self.nextOfficer()

        # PoliceSearch
        if (cmd.clue if reported else self.trackingFacade.isClue(cmd.at)):
            self.ee.emit(ClueFound.id, ClueFound(cmd.at))
            return self.nextOfficer()
        self.ee.emit(EmptyFound.id, EmptyFound(cmd.at))
        self.searched.append(cmd.at)
        self.searching = True
        if self.choosableSpots():
            self.ee.emit(MultiSpotActivated.id, MultiSpotActivated(self.choosableSpots()))
            return None
        return self.nextOfficer()
