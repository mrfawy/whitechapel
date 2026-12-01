from pymitter import EventEmitter

from commands.police_commands import PoliceActor
from components.graph.graph_facade import GraphFacade
from components.track.actor_type import ActorType
from components.track.police_tracker import PoliceTracker
from events.police_events import PolicePlaced


def test_getPossiblePoliceMove_NonOccubied():
    ee = EventEmitter()

    policeTracker = PoliceTracker(ee, GraphFacade())

    agentLoc = policeTracker.graphFacade.gPolice.populatePoliceLoc("n81")

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_1),
            at=agentLoc,
        ),
    )

    res = policeTracker.getPossibleMoves(ActorType.police_1)
    ids = [loc.id for loc in res]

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

    policeTracker = PoliceTracker(ee, GraphFacade())
    agentLoc = policeTracker.graphFacade.gPolice.populatePoliceLoc("n81")

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(actor=PoliceActor(actorType=ActorType.police_1), at=agentLoc),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_2),
            at=policeTracker.graphFacade.gPolice.populatePoliceLoc("n74"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_3),
            at=policeTracker.graphFacade.gPolice.populatePoliceLoc("n70"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_4),
            at=policeTracker.graphFacade.gPolice.populatePoliceLoc("n77"),
        ),
    )

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            actor=PoliceActor(actorType=ActorType.police_5),
            at=policeTracker.graphFacade.gPolice.populatePoliceLoc("n56"),
        ),
    )

    res = policeTracker.getPossibleMoves(ActorType.police_1)
    ids = [loc.id for loc in res]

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
