from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.tracking_facade import TrackingFacade
from fsm.level1_state import Level1State


def test_level1Start():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lv1 = Level1State(ee, tf, gf)
    lv1.onEntry()
    assert tf.getNight() == 0
