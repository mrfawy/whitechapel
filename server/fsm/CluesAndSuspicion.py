from commands.PoliceCommands import PoliceActor, PoliceArrest, PoliceSearch
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from fsm.LevelConfig import LevelConfig

import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command, Noop
from events.GameEvent import ActorActivated, ActorType, SpotActivated
from events.JackEvent import ClueFound, EmptyFound, JackArrested
from events.PoliceEvent import ArrestFailed

from fsm.LevelConfig import LevelConfig
from collections import deque

from fsm.State import State

import fsm.EscapeTheNight as es


class CluesAndSuspicion(State):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(CluesAndSuspicion, self).__init__(ee, trackingFacade, graphFacade)

        self.id = "CluesAndSuspicion"
        self.levelConfig = levelConfig  # prepare the scene

        self.queue = deque(
            [
                ActorType.police_1,
                ActorType.police_2,
                ActorType.police_3,
                ActorType.police_4,
                ActorType.police_5,
            ]
        )
        self.spot_queue = deque()
        self.ee.on(ActorActivated.id, self.onActorActivated)
        self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))

    def onEntry(self):
        logging.info("CluesAndSuspicion...")

    def onExit(self):
        self.ee.off(ActorActivated.id, self.onActorActivated)

    def onActorActivated(self, ev: ActorActivated):
        # populate active spots queue
        policeLoc = self.trackingFacade.getPoliceLocation(
            self.trackingFacade.getActiveActor()
        )
        self.spot_queue = deque(self.graphFacade.adjSpots(policeLoc))
        # n252 police cross has no spots!
        if self.spot_queue:
            self.ee.emit(SpotActivated.id, SpotActivated(self.spot_queue.popleft()))

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        if actor != self.trackingFacade.getActiveActor():
            return [Noop()]
        # either search/arrest spot x
        possibleCommands = []
        actor: Actor = self.trackingFacade.getActiveActor()
        spot: Optional[JackLocation] = self.trackingFacade.getActiveSpot()
        if spot:
            possibleCommands.append(
                PoliceSearch(police=PoliceActor(actorType=actor.actorType), at=spot)
            )
            possibleCommands.append(
                PoliceArrest(police=PoliceActor(actorType=actor.actorType), at=spot)
            )
        # n252 police cross has no spots!
        else:
            possibleCommands.append(Noop())

        return possibleCommands

    def processCmd(self, cmd: Command, actor: Actor):
        if actor != self.trackingFacade.getActiveActor():
            return
        if isinstance(cmd, Noop) or (
            isinstance(cmd, PoliceSearch)
            or isinstance(cmd, PoliceArrest)
            and cmd.at.id in [l.at.id for l in self.getAvailableCommands(actor)]
        ):
            # no spots to search/arrest
            if isinstance(cmd, Noop):
                if len(self.queue):  # move to next agent
                    self.ee.emit(
                        ActorActivated.id, ActorActivated(self.queue.popleft())
                    )
                else:  # proceed to next state
                    return self.proceedNextState()

            elif isinstance(cmd, PoliceSearch):
                # found clue
                if self.trackingFacade.isClue(cmd.at):
                    self.ee.emit(ClueFound.id, ClueFound(cmd.at))
                else:
                    self.ee.emit(EmptyFound.id, EmptyFound(cmd.at))

                # activate next spot
                if len(self.spot_queue):
                    self.ee.emit(
                        SpotActivated.id, SpotActivated(self.spot_queue.popleft())
                    )

                elif len(self.queue):  # all spots used, move to next agent
                    self.ee.emit(
                        ActorActivated.id, ActorActivated(self.queue.popleft())
                    )
                else:  # proceed to next state
                    return self.proceedNextState()

            # if issued arrest, move on to next agent if possible
            if isinstance(cmd, PoliceArrest):
                # if jack is busted!!
                if self.trackingFacade.getJackLoc() == cmd.at:
                    self.ee.emit(JackArrested.id, JackArrested())
                    return
                self.ee.emit(ArrestFailed.id, ArrestFailed(cmd.police, cmd.at))

                if len(self.queue):  # move to next agent
                    self.ee.emit(
                        ActorActivated.id, ActorActivated(self.queue.popleft())
                    )
                else:  # proceed to next state
                    return self.proceedNextState()

        else:
            logging.warning(
                f"wrong command args {cmd},expecting {self.getAvailableCommands(actor)}, but got{cmd}"
            )
            super().processCmd(cmd, actor)

    def proceedNextState(self):
        return es.EscapeTheNight(
            self.ee, self.trackingFacade, self.graphFacade, self.levelConfig
        )
