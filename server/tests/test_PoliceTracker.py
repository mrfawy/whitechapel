from pymitter import EventEmitter
import GraphLoader as gl
from commands.PoliceCommands import PoliceActor
from components.ActiveActorTracker import Actor
from components.PoliceTracker import PoliceTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from components.graph.PoliceGraph import PoliceGraph
from events.GameEvent import ActorType
from events.PoliceEvent import PolicePlaced


def test_getPossiblePoliceMove_NonOccubied():
    ee = EventEmitter()

    import os

    print("pwd=" + os.getcwd())
    g = gl.loadGraph()
    gJack = JackGraph(gl.calcJackGraph(g))
    gPolice = PoliceGraph(gl.calcPoliceGraph(g))
    gBoard = BoardGraph(g)
    policeTracker = PoliceTracker(ee, gPolice, gBoard)

    agentLoc = gPolice.populatePoliceLoc("n81")

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_1),
            at=agentLoc,
        ),
    )

    res = policeTracker.getPossibleMoves(ActorType.police_1)
    ids = [l.id for l in res]

    expected = [
        "n81",  # self
        "n74",
        "n70",
        "n72",
        "n64",
        "n61",
        "n58",
        "n60",
        "n65",
        "n56",
        "n77",
        "n79",
        "n78",
        "n76",
        "n73",
        "n67",
    ]
    for i in ids:
        assert i in expected
    assert len(ids) == len(expected)


def test_getPossiblePoliceMove_Occupied():
    ee = EventEmitter()

    import os

    print("pwd=" + os.getcwd())
    g = gl.loadGraph()
    gJack = JackGraph(gl.calcJackGraph(g))
    gPolice = PoliceGraph(gl.calcPoliceGraph(g))
    gBoard = BoardGraph(g)
    policeTracker = PoliceTracker(ee, gPolice, gBoard)

    agentLoc = gPolice.populatePoliceLoc("n81")

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(actor=PoliceActor(actorType=ActorType.police_1), at=agentLoc),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_2),
            at=gPolice.populatePoliceLoc("n74"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_3),
            at=gPolice.populatePoliceLoc("n70"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_4),
            at=gPolice.populatePoliceLoc("n77"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_5),
            at=gPolice.populatePoliceLoc("n56"),
        ),
    )

    res = policeTracker.getPossibleMoves(ActorType.police_1)
    ids = [l.id for l in res]

    expected = [
        "n81",  # self
        "n72",
        "n64",
        "n61",
        "n58",
        "n60",
        "n65",
        "n79",
        "n78",
        "n76",
        "n73",
        "n67",
    ]
    for i in ids:
        assert i in expected
    assert len(ids) == len(expected)
