"""Fixtures shared by the engine tests."""

import pytest
from pymitter import EventEmitter

from packages.env.tests.engine import Engine
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.police_tracker import PoliceTracker
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.game_fsm import GameFSM


@pytest.fixture
def engine() -> Engine:
    return Engine.new()


@pytest.fixture
def ee(engine) -> EventEmitter:
    return engine.ee


@pytest.fixture
def gf(engine) -> GraphFacade:
    return engine.gf


@pytest.fixture
def tf(engine) -> TrackingFacade:
    return engine.tf


@pytest.fixture
def fsm(engine) -> GameFSM:
    return engine.fsm


@pytest.fixture
def everyCrossingHeld(monkeypatch):
    """Officers on every crossing of the board: Jack has no normal move left."""
    crossings = GraphFacade().getAllCrossings()
    monkeypatch.setattr(PoliceTracker, "getAllPoliceLocations", lambda self: crossings)
