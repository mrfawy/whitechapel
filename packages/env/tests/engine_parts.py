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

    ee: EventEmitter
    gf: GraphFacade
    tf: TrackingFacade
    rng: random.Random
    fsm: GameFSM

    @classmethod
    def new(cls, mode: GameMode = GameMode.simulated, seed: int = 0) -> "EngineParts":
        """The pieces of a fresh game; `seed` seeds its generator (a test drawing
        several setups gives each its own)."""
        ee, gf, rng = EventEmitter(), GraphFacade(), random.Random(seed)
        tf = TrackingFacade(ee, gf, seed=None, belief=BeliefSettings())
        return cls(ee, gf, tf, rng, GameFSM(ee, tf, gf, mode, rng))

    def placeOfficers(self, crossings: list[PoliceLocation]):
        """Officers 1, 2, ... on these crossings, in order."""
        for officer, crossing in zip(OFFICERS, crossings, strict=False):
            emit(self.ee, PolicePlaced(Actor(actorType=officer), crossing))
