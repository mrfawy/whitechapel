"""Fixtures shared by the engine tests."""

import pytest
from pymitter import EventEmitter

from packages.env.tests.engine_parts import EngineParts
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.game_fsm import GameFSM


@pytest.fixture
def engine() -> EngineParts:
    return EngineParts.new()


@pytest.fixture
def events(engine) -> EventEmitter:
    return engine.events


@pytest.fixture
def graphFacade(engine) -> GraphFacade:
    return engine.graphFacade


@pytest.fixture
def trackingFacade(engine) -> TrackingFacade:
    return engine.trackingFacade


@pytest.fixture
def fsm(engine) -> GameFSM:
    return engine.fsm
