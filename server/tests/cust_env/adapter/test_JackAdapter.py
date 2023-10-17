from pymitter import EventEmitter
from commands.Command import Noop
from commands.JackCommands import MoveJackNormal

from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from cust_env.adapter.JackAdapter import JackAdapter


def test_actionToCmd():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = JackAdapter(tf, gf)

    assert isinstance(adapter.actionToCmd(0), Noop)
    assert isinstance(adapter.actionToCmd(1), MoveJackNormal)
    assert adapter.jackLoc_idx_n[0] == adapter.actionToCmd(1).to


def test_commandsToMask():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = JackAdapter(tf, gf)
    m = adapter.commandsToMask([Noop()])
    assert m[0] == 1

    m = adapter.commandsToMask([MoveJackNormal(to=adapter.jackLoc_idx_n[194])])
    assert m[195] == 1
