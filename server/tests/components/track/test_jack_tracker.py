# test_with_pytest.py
from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.jack_tracker import JackTracker
from events.jack_events import JackMoved, JackPlaced, JackSelectedHideout


def test_JackPlaced():
    ee = EventEmitter()
    gf = GraphFacade()
    jt = JackTracker(ee, gf)

    spot = gf.populateSpot("n83")
    assert jt.jackLoc is None
    ee.emit(
        JackPlaced.id,
        JackPlaced(at=spot),
    )

    assert jt.jackLoc == spot


def test_JackMoved():
    ee = EventEmitter()
    gf = GraphFacade()
    jt = JackTracker(ee, gf)

    spot = gf.populateSpot("n83")
    assert jt.jackLoc is None

    ee.emit(
        JackSelectedHideout.id,
        JackSelectedHideout(at=gf.populateSpot("n83")),
    )

    ee.emit(
        JackPlaced.id,
        JackPlaced(at=gf.populateSpot("n85")),
    )
    ee.emit(
        JackMoved.id,
        JackMoved(to=spot),
    )

    assert jt.jackLoc == spot
