"""The engine's parts for a test, wired as Game wires them (packages/env/tests/conftest.py
hands them out as fixtures)."""

import random
from dataclasses import dataclass

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.police_events import PolicePlaced
from whitechapel.env.fsm.game_fsm import GameFSM
from whitechapel.env.fsm.game_mode import GameMode


@dataclass
class EngineParts:
    """An event bus, the board, the trackers, the game's generator and the game
    FSM, no game started: a test puts the pieces where it needs them and enters
    a state itself."""

    events: EventEmitter
    graphFacade: GraphFacade
    trackingFacade: TrackingFacade
    rng: random.Random
    fsm: GameFSM

    @classmethod
    def new(cls, mode: GameMode = GameMode.simulated, seed: int = 0) -> "EngineParts":
        """The pieces of a fresh game; `seed` seeds its generator (a test drawing
        several setups gives each its own)."""
        events, graphFacade, rng = EventEmitter(), GraphFacade(), random.Random(seed)
        trackingFacade = TrackingFacade(events, graphFacade, seed=None, belief=BeliefSettings())
        return cls(events, graphFacade, trackingFacade, rng, GameFSM(events, trackingFacade, graphFacade, mode, rng))

    def placeOfficers(self, crossings: list[PoliceLocation]):
        """Officers 1, 2, ... on these crossings, in order."""
        placeOfficers(self.events, crossings)


def placeOfficers(events: EventEmitter, crossings: list[PoliceLocation]) -> None:
    """Officers 1, 2, ... on these crossings, in order."""
    for officer, crossing in zip(OFFICERS, crossings, strict=False):
        emit(events, PolicePlaced(Actor(actorType=officer), crossing))
