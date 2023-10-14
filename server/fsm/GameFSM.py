from pymitter import EventEmitter
import logging
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import GameReset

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
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        super(GameFSM, self).__init__(ee, trackingFacade, graphFacade)
        self.ee.on(GameReset.id, self.onGameReset)

    def onGameReset(self, arg):
        self.switchToState(Level1State(self.ee, self.trackingFacade, self.graphFacade))
