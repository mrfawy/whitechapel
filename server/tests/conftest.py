"""Fixtures shared by the engine tests."""

import pytest

from components.graph.graph_facade import GraphFacade
from components.track.police_tracker import PoliceTracker


@pytest.fixture
def everyCrossingHeld(monkeypatch):
    """Officers on every crossing of the board: Jack has no normal move left."""
    crossings = GraphFacade().getAllCrossings()
    monkeypatch.setattr(PoliceTracker, "getAllPoliceLocations", lambda self: crossings)
