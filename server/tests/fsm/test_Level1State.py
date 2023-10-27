from pymitter import EventEmitter

from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from fsm.Level1State import Level1State


def test_level1Start():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lv1 = Level1State(ee, tf, gf)
    lv1.onEntry()
    assert tf.getNight() == 0
