from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.graph.GraphFacade import GraphFacade
from components.graph.JackGraph import JackLocation
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from events.PoliceEvent import PoliceMoved
from fsm.FSM import FSM
from fsm.JackLost import JackLost
from fsm.LevelConfig import LevelConfig

import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from commands.JackCommands import MoveJackNormal
from events.GameEvent import ActorActivated, ActorType, SpotActivated
from events.JackEvent import ClueFound, JackHasNoValidMoves, JackMoved

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig
from collections import deque


class CluesAndSuspicion(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super(CluesAndSuspicion, self).__init__(ee, trackingFacade, graphFacade)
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

    def onEntry(self):
        logging.info("CluesAndSuspicion...")
        self.ee.emit(ActorActivated.id, ActorActivated(self.queue.popleft()))

    def onActorActivated(self, ev: ActorActivated):
        # populate active spots queue

        policeLoc = self.trackingFacade.getPoliceLocation(
            self.trackingFacade.getActiveActor()
        )
        self.spot_queue = deque(self.graphFacade.adjSpots(policeLoc))
        self.ee.emit(SpotActivated.id, SpotActivated(self.spot_queue.popleft()))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # either search/arrest spot x
        self.possibleCommands = []
        actor: Actor = self.trackingFacade.getActiveActor()
        spot: Optional[JackLocation] = self.trackingFacade.getActiveSpot()
        if spot:
            self.possibleCommands.append(
                PoliceSearch(police=PoliceActor(actorType=actor.actorType), at=spot)
            )
            self.possibleCommands.append(
                PoliceArrest(police=PoliceActor(actorType=actor.actorType), at=spot)
            )

        return self.possibleCommands

    def processCmd(self, cmd: Command):
        isValid = False
        if (
            isinstance(cmd, PoliceSearch)
            or isinstance(cmd, PoliceArrest)
            and cmd.at.id in [l.at.id for l in self.possibleCommands]
        ):
            if isinstance(cmd, PoliceSearch):
                # found clue
                if self.trackingFacade.isClue(cmd.at):
                    self.ee.emit(ClueFound.id, ClueFound(cmd.at))
                # activate next spot
                if len(self.spot_queue):
                    self.ee.emit(
                        SpotActivated.id, SpotActivated(self.spot_queue.popleft())
                    )

                elif len(self.queue):  # all spots used, move to next agent
                    self.ee.emit(
                        ActorActivated.id, ActorActivated(self.queue.popleft())
                    )
                else:  # proceed to next state (level++, r jack win)
                    raise Exception("not implemented")

            # if issued arrest, move on to next agent if possible
            if isinstance(cmd, PoliceArrest):
                # if jack is busted!!
                if self.trackingFacade.getJackLoc() == cmd.at:
                    self.switchToState(JackLost(self.ee))

                if len(self.queue):  # move to next agent
                    self.ee.emit(
                        ActorActivated.id, ActorActivated(self.queue.popleft())
                    )
                else:  # proceed to next state (level++, r jack win)
                    raise Exception("not implemented")

        else:
            logging.error(
                f"wrong command args {cmd},expecting MoveJack to {self.possibleCommands}, but got{cmd.at}"
            )
            return self
