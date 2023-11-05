from pymitter import EventEmitter

from components.graph.GraphFacade import GraphFacade
from components.track.MoveTracker import MoveTracker
from components.track.NavTracker import NavTracker
from components.track.PoliceTracker import PoliceTracker
from events.JackEvent import EmptyFound, JackKilled, JackMoved


def test_JackKilled():
    ee = EventEmitter()
    gf = GraphFacade()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    nt = NavTracker(ee, pt, mt, gf)

    assert 0 == sum(nt.calcBelief().values())
    l = gf.populateSpot("n83")
    ee.emit(JackKilled.id, JackKilled(at=l))

    assert 1 == sum(nt.calcBelief().values())
    assert 1 == nt.calcBelief()[l]


# in certain night jack kills 2
def test_JackKilledMulti():
    ee = EventEmitter()
    gf = GraphFacade()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    nt = NavTracker(ee, pt, mt, gf)

    assert 0 == sum(nt.calcBelief().values())
    l1 = gf.populateSpot("n83")
    ee.emit(JackKilled.id, JackKilled(at=l1))
    l2 = gf.populateSpot("n85")
    ee.emit(JackKilled.id, JackKilled(at=l2))

    assert 1 == sum(nt.calcBelief().values())
    assert 0.5 == nt.calcBelief()[l1]
    assert 0.5 == nt.calcBelief()[l2]


def test_jackMoveNormalDist():
    ee = EventEmitter()
    gf = GraphFacade()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    nt = NavTracker(ee, pt, mt, gf)

    assert 0 == sum(nt.calcBelief().values())
    l = gf.populateSpot("n83")
    ee.emit(JackKilled.id, JackKilled(at=l))
    ee.emit(JackMoved.id, JackMoved(to=None))

    # dist 0 from origin
    assert nt.calcDist()[l] == 0
    for adj in gf.gJack.getAdj(l):
        assert nt.calcDist()[adj] == 1


def test_jackMoveNormal():
    ee = EventEmitter()
    gf = GraphFacade()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    nt = NavTracker(ee, pt, mt, gf)

    assert 0 == sum(nt.calcBelief().values())
    l1 = gf.populateSpot("n83")
    ee.emit(JackKilled.id, JackKilled(at=l1))
    ee.emit(JackMoved.id, JackMoved(to=None))

    # all adjacent has equal wieghts
    assert 1 == round(sum(nt.calcBelief().values()))
    for adj in gf.gJack.getAdj(l1):
        assert nt.calcBelief()[adj] > 0


def test_EmptyFound():
    ee = EventEmitter()
    gf = GraphFacade()
    pt = PoliceTracker(ee, gf)
    mt = MoveTracker(ee)
    nt = NavTracker(ee, pt, mt, gf)

    l1 = gf.populateSpot("n83")
    ee.emit(JackKilled.id, JackKilled(at=l1))

    # move twice
    ee.emit(JackMoved.id, JackMoved(to=None))
    assert len(nt.nav.nodes) == 9
    ee.emit(JackMoved.id, JackMoved(to=None))
    assert len(nt.nav.nodes) == 23

    assert "n43" in nt.nav.nodes
    assert "n52" in nt.nav.nodes
    ee.emit(EmptyFound.id, EmptyFound(at=gf.populateSpot("n43")))
    assert not "n52" in nt.nav.nodes
