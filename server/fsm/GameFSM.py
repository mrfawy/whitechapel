from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import GameReset

from fsm.FSM import FSM
from fsm.Level1State import Level1State


class GameFSM(FSM):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        super(GameFSM, self).__init__(ee, trackingFacade, graphFacade)
        self.ee.on(GameReset.id, self.onGameReset)

    def onGameReset(self, arg):
        self.switchToState(Level1State(self.ee, self.trackingFacade, self.graphFacade))
