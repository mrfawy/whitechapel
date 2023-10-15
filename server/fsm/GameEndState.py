import logging
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from fsm.FSM import FSM


class GameEndState(FSM):
    def __init__(self, ee: EventEmitter, tf: TrackingFacade, gf: GraphFacade):
        super(GameEndState, self).__init__(ee, tf, gf)

    def onEntry(self):
        return logging.info(f"game end")
