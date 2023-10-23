from pymitter import EventEmitter
from commands.Command import Noop
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch

from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from cust_env.adapter.PoliceAdapter import PoliceAdapter
from events.GameEvent import ActorActivated, ActorType, SpotActivated
from events.PoliceEvent import PolicePlaced


def test_actionToCmd():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = PoliceAdapter(tf, gf)
    spot = adapter.jackLoc_idx_n[1]
    ee.emit(ActorActivated.id, ActorActivated(actorType=ActorType.police_1))
    ee.emit(SpotActivated.id, SpotActivated(spot=spot))
    ee.emit(
        PolicePlaced.id,
        PolicePlaced(
            PoliceActor(actorType=ActorType.police_1), at=adapter.policeLoc_idx_n[5]
        ),
    )
    assert isinstance(adapter.actionToCmd(0), Noop)

    assert isinstance(adapter.actionToCmd(1), PoliceSearch)
    assert adapter.actionToCmd(1).at == spot
    assert adapter.actionToCmd(1).police.actorType == ActorType.police_1

    assert isinstance(adapter.actionToCmd(2), PoliceArrest)
    assert adapter.actionToCmd(2).at == spot
    assert adapter.actionToCmd(2).police.actorType == ActorType.police_1

    assert isinstance(adapter.actionToCmd(3), MovePolice)
    assert adapter.policeLoc_idx_n[0] == adapter.actionToCmd(3).to
    assert adapter.actionToCmd(3).police.actorType == ActorType.police_1


def test_commandsToMask():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    adapter = PoliceAdapter(tf, gf)

    m = adapter.commandsToMask([Noop()])
    assert m[0] == 1

    actor = PoliceActor(actorType=ActorType.police_1)
    m = adapter.commandsToMask(
        [PoliceSearch(police=actor, at=adapter.jackLoc_idx_n[194])]
    )
    assert m[1] == 1

    m = adapter.commandsToMask(
        [PoliceArrest(police=actor, at=adapter.jackLoc_idx_n[194])]
    )
    assert m[2] == 1

    m = adapter.commandsToMask(
        [MovePolice(police=actor, to=adapter.policeLoc_idx_n[0])]
    )
    assert m[3] == 1
