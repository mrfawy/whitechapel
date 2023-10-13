from commands.PoliceCommands import MovePolice, PoliceActor
from components.ActiveActorTracker import ActiveActorTracker
from events.PoliceEvent import PoliceMoved
from fsm.CluesAndSuspicion import CluesAndSuspicion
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


class HuntingTheMonster(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        levelConfig: LevelConfig,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(HuntingTheMonster, self).__init__(ee)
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

        self.ee.on(PoliceMoved.id, self.onPoliceMoved)

    def onPoliceMoved(self, ev: PoliceMoved):
        # activate next actor
        idx = self.policeTurnSeq.index(self.activeActorTracker.activeActor.actorType)
        if idx < len(self.policeTurnSeq) - 1:
            self.ee.emit(ActorActivated.id, ActorActivated(self.policeTurnSeq[idx + 1]))
        else:
            # if last police moved, go next state
            self.switchToState(
                CluesAndSuspicion(
                    self.ee,
                    self.levelConfig,
                    self.jackTracker,
                    self.policeTracker,
                    self.activeActorTracker,
                )
            )

    def onEntry(self):
        logging.info("Hunting the monster...")
        self.ee.emit(ActorActivated.id, ActorActivated(self.policeTurnSeq[0]))

    def getAvailableCommands(self) -> Optional[List[Command]]:
        # current police can move to
        self.possibleCommands = []

        currentActorType = self.activeActorTracker.activeActor.actorType

        for m in self.policeTracker.getPossibleMoves(currentActorType):
            self.possibleCommands.append(
                MovePolice(police=PoliceActor(actorType=currentActorType), to=m)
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
