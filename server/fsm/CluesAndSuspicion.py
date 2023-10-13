from commands.PoliceCommands import MovePolice, PoliceActor, PoliceSearch
from components.ActiveActorTracker import ActiveActorTracker
from events.PoliceEvent import PoliceMoved
from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig

import logging
from typing import Optional, List
from pymitter import EventEmitter
from commands.Command import Command
from commands.JackCommands import MoveJackNormal
from components.JackTracker import JackTracker
from components.PoliceTracker import PoliceTracker
from events.GameEvent import ActorActivated, ActorType
from events.JackEvent import JackHasNoValidMoves, JackMoved

from fsm.FSM import FSM
from fsm.LevelConfig import LevelConfig


class CluesAndSuspicion(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        levelConfig: LevelConfig,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(CluesAndSuspicion, self).__init__(ee)
        self.levelConfig = levelConfig  # prepare the scene
        self.jackTracker = jackTracker
        self.policeTracker = policeTracker
        self.activeActorTracker = activeActorTracker

        self.policeTurnSeq = [
            ActorType.police_1,
            ActorType.police_2,
            ActorType.police_3,
            ActorType.police_4,
            ActorType.police_5,
        ]

    def onEntry(self):
        logging.info("CluesAndSuspicion...")
        self.ee.emit(ActorActivated.id, ActorActivated(self.policeTurnSeq[0]))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # either search/arrest spot x
        self.possibleCommands = []
        currentActorType = self.activeActorTracker.activeActor.actorType

        for s in spots:
            self.possibleCommands.append(
                PoliceSearch(police=PoliceActor(actorType=currentActorType), to=m)
            )

            self.possibleCommands.append(
                PoliceArrest(police=PoliceActor(actorType=currentActorType), to=m)
            )

        return self.possibleCommands
