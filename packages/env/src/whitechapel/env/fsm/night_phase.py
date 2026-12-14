from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.state import State


class NightPhase(State):
    """A phase of one night, played by that night's rules (`night`); the next
    phase of the same night gets the same night (GameFSM.nextState)."""

    def __init__(
        self,
        events: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        night: Night,
    ):
        super().__init__(events, trackingFacade, graphFacade)
        self.night = night
