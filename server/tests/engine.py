"""The engine's parts for a test, wired as Game wires them (tests/conftest.py
hands them out as fixtures)."""

from dataclasses import dataclass

from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.graph.police_location import PoliceLocation
from components.track.actor import Actor
from components.track.actor_type import OFFICERS
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.police_events import PolicePlaced
from fsm.game_fsm import GameFSM
from fsm.game_options import GameOptions


@dataclass
class Engine:
    """An event bus, the board, the trackers and the game FSM, no game started:
    a test puts the pieces where it needs them and enters a state itself."""

    ee: EventEmitter
    gf: GraphFacade
    tf: TrackingFacade
    fsm: GameFSM

    @classmethod
    def new(cls, options: GameOptions = GameOptions()) -> "Engine":
        ee, gf = EventEmitter(), GraphFacade()
        tf = TrackingFacade(ee, gf)
        return cls(ee, gf, tf, GameFSM(ee, tf, gf, options))

    def placeOfficers(self, crossings: list[PoliceLocation]):
        """Officers 1, 2, ... on these crossings, in order."""
        for officer, crossing in zip(OFFICERS, crossings, strict=False):
            emit(self.ee, PolicePlaced(Actor(actorType=officer), crossing))
