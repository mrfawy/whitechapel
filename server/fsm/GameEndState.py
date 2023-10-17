import logging
from networkx.readwrite.gml import Enum
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from fsm.State import State


class GameStatusReason(Enum):
    JackHasNoValidMoves = 0
    JackArrested = 1
    JackArrivedHideout = 2


class GameEndState(State):
    def __init__(
        self,
        ee: EventEmitter,
        tf: TrackingFacade,
        gf: GraphFacade,
        jackWon: bool,
        reason: GameStatusReason,
    ):
        super(GameEndState, self).__init__(ee, tf, gf)
        self.jackWon = jackWon
        self.reason = reason

    def onEntry(self):
        return logging.info(f"game end, jackwon:{self.jackWon},reason:{self.reason}")
