# test_with_pytest.py
from pymitter import EventEmitter

from components.graph.GraphFacade import GraphFacade
from components.track.JackTracker import JackTracker
from events.JackEvent import JackMoved, JackPlaced, JackSelectedHideout


def test_JackPlaced():
    ee = EventEmitter()
    gf = GraphFacade()
    jt = JackTracker(ee, gf)

    l = gf.populateSpot("n83")
    assert jt.jackLoc == None
    ee.emit(
        JackPlaced.id,
        JackPlaced(at=l),
    )

    assert jt.jackLoc == l


def test_JackMoved():
    ee = EventEmitter()
    gf = GraphFacade()
    jt = JackTracker(ee, gf)

    l = gf.populateSpot("n83")
    assert jt.jackLoc == None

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
        JackMoved(to=l),
    )

    assert jt.jackLoc == l
