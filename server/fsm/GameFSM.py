from pymitter import EventEmitter
import logging
from commands.Command import Command
from commands.GameCommands import DummyHell
from commands.JackCommands import JackLocation
from commands.PoliceCommands import PoliceActor, PoliceLocation

from pydantic import BaseModel
from typing import List, Optional
from components.ActiveActorTracker import ActiveActorTracker
from components.JackTracker import JackTracker
from components.PoliceTracker import PoliceTracker
from components.graph.JackGraph import JackGraph
from components.graph.PoliceGraph import PoliceGraph
from events.GameEvent import GameReset

from events.JackEvent import JackPlaced
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.FSM import FSM
from fsm.Level1State import Level1State
from fsm.State import State


class Level2State(State):
    def __init__(self, ee: EventEmitter):
        super(Level2State, self).__init__(ee)

    def onEntry(self):
        return logging.info("enter level1")


class GameEndState(State):
    def __init__(self, ee: EventEmitter, jackWon: bool):
        super(GameEndState, self).__init__(ee)
        self.jackWon = jackWon

    def onEntry(self):
        return logging.info(f"game end:jackWon{self.jackWon}")


class GameFSM(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        jackTracker: JackTracker,
        policeTracker: PoliceTracker,
        activeActorTracker: ActiveActorTracker,
    ):
        super(GameFSM, self).__init__(ee)
        self.jackTracker = jackTracker
        self.policeTracker = policeTracker
        self.activeActorTracker = activeActorTracker
        self.ee.on(GameReset.id, self.onGameReset)

    def onGameReset(self, arg):
        self.switchToState(
            Level1State(
                self.ee, self.jackTracker, self.policeTracker, self.activeActorTracker
            )
        )
