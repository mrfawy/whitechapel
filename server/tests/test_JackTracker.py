# test_with_pytest.py


from components.JackTracker import JackTracker

from pymitter import EventEmitter

import GraphLoader as gl
from components.PoliceTracker import PoliceTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from components.graph.PoliceGraph import PoliceGraph
from events.GameEvent import ActorType


def test_getPossibleNormalMoves_NonBlocked():
    ee = EventEmitter()

    import os

    print("pwd=" + os.getcwd())
    g = gl.loadGraph()
    gJack = JackGraph(gl.calcJackGraph(g))
    gBoard = BoardGraph(g)
    gPolice = PoliceGraph(gl.calcPoliceGraph(g))

    jackTracker = JackTracker(ee, gJack, gBoard)
    jackLoc = gJack.populateJackLoc("n83")

    policeTracker = PoliceTracker(ee, gPolice, gBoard)
    res = jackTracker.getPossibleNormalMoves(jackLoc, policeTracker)
    ids = [l.id for l in res]
    expected = [
        "n71",
        "n68",
        "n0",
        "n63",
        "n80",
        "n82",
        "n41",
        "n43",
    ]
    for i in ids:
        assert i in expected
    assert len(ids) == len(expected)


def test_getPossibleNormalMoves_Blocked():
    ee = EventEmitter()
    gJack = JackGraph(gl.calcJackGraph(gl.loadGraph()))
    gBoard = BoardGraph(gl.loadGraph())
    gPolice = PoliceGraph(gl.calcPoliceGraph(gl.loadGraph()))

    jackTracker = JackTracker(ee, gJack, gBoard)
    jackLoc = gJack.populateJackLoc("n83")

    policeTracker = PoliceTracker(ee, gPolice, gBoard)
    policeTracker.policeLoc[ActorType.police_1] = gPolice.populatePoliceLoc("n74")
    policeTracker.policeLoc[ActorType.police_2] = gPolice.populatePoliceLoc("n77")

    res = jackTracker.getPossibleNormalMoves(jackLoc, policeTracker)
    ids = [l.id for l in res]
    assert len(ids) == 1
    assert "n80" in ids


def test_getPossibleNormalMoves_BlockedAll():
    ee = EventEmitter()
    gJack = JackGraph(gl.calcJackGraph(gl.loadGraph()))
    gBoard = BoardGraph(gl.loadGraph())
    gPolice = PoliceGraph(gl.calcPoliceGraph(gl.loadGraph()))

    jackTracker = JackTracker(ee, gJack, gBoard)
    jackLoc = gJack.populateJackLoc("n83")

    policeTracker = PoliceTracker(ee, gPolice, gBoard)
    policeTracker.policeLoc[ActorType.police_1] = gPolice.populatePoliceLoc("n74")
    policeTracker.policeLoc[ActorType.police_2] = gPolice.populatePoliceLoc("n77")
    policeTracker.policeLoc[ActorType.police_3] = gPolice.populatePoliceLoc("n81")

    res = jackTracker.getPossibleNormalMoves(jackLoc, policeTracker)
    print(f"xx:{res}")
    assert len(res) == 0
