import random
from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from cust_env.adapter.EnvAdapter import EnvAdapter


def test_mapId2Idx_jack():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = EnvAdapter(tf, gf)

    assert len(adapter.jackLoc_idx_n) == len(gf.getAllSpots())
    l = random.choice(gf.getAllSpots())
    assert adapter.jackLoc_idx_n[l.idx] == l


def test_mapId2Idx_police():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = EnvAdapter(tf, gf)

    assert len(adapter.policeLoc_idx_n) == len(gf.getAllCrossings())  # 243
    l = random.choice(gf.getAllCrossings())
    assert adapter.policeLoc_idx_n[l.idx] == l
