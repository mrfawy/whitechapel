from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.tracking_facade import TrackingFacade
from fsm.level_config import LevelConfig
from fsm.state import State


class NightPhase(State):
    """A phase of one night, played by that night's rules (levelConfig); the next
    phase of the same night gets them too (GameFSM.nextState)."""

    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        levelConfig: LevelConfig,
    ):
        super().__init__(ee, trackingFacade, graphFacade)
        self.levelConfig = levelConfig
