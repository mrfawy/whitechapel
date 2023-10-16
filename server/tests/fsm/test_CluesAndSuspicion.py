from pymitter import EventEmitter
from commands.PoliceCommands import PoliceActor, PoliceArrest, PoliceSearch

from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType, NightAdvanced
from events.JackEvent import JackPlaced
from events.LevelEvent import MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.EscapeTheNight import EscapeTheNight
from fsm.FSM import FSM
from fsm.GameEndState import GameEndState
from fsm.Level2State import Level2State
from fsm.Level3State import Level3State
from fsm.Level4State import Level4State
from fsm.LevelConfig import LevelConfig


def cycleAllSearchSpots(night):
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    selectedPoliceSpots = GraphFacade().getMarkedSpots_yellow()[:5]
    placePolice(ee, selectedPoliceSpots)

    # set night==1
    ee.emit(NightAdvanced.id, NightAdvanced(night))
    ee.emit(MoveTrackSet.id, MoveTrackSet(20))  # last move
    s = FSM(ee, tf, gf)
    s.switchToState(CluesAndSuspicion(ee, tf, gf, lxConfig))
    # for all police
    for i, act in enumerate(
        [
            ActorType.police_1,
            ActorType.police_2,
            ActorType.police_3,
            ActorType.police_4,
            ActorType.police_5,
        ]
    ):
        assert tf.getActiveActor().actorType == act
        # cycle through all adjacent
        for spot in gf.adjSpots(selectedPoliceSpots[i]):
            assert tf.getActiveSpot() == spot
            assert len(s.getAvailableCommands()) == 2  # search|arrest
            assert isinstance(s.getAvailableCommands()[0], PoliceSearch)
            s.processCmd(s.getAvailableCommands()[0])  # search

    return s


def test_search():
    s = cycleAllSearchSpots(1)
    assert s.trackingFacade.getNight() == 2
    assert isinstance(s.currentState, EscapeTheNight)  # level2

    s = cycleAllSearchSpots(2)
    assert isinstance(s.currentState, EscapeTheNight)  # level3

    s = cycleAllSearchSpots(3)
    assert isinstance(s.currentState, EscapeTheNight)  # level4

    s = cycleAllSearchSpots(4)
    assert isinstance(s.currentState, GameEndState)


def test_arrest_nojack():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    selectedPoliceSpots = GraphFacade().getMarkedSpots_yellow()[:5]
    placePolice(ee, selectedPoliceSpots)
    # set night==1
    ee.emit(NightAdvanced.id, NightAdvanced(1))

    s = FSM(ee, tf, gf)
    s.switchToState(CluesAndSuspicion(ee, tf, gf, lxConfig))
    # place jack
    ee.emit(JackPlaced.id, JackPlaced(at=gf.gJack.populateJackLoc("n406")))
    # for all police

    agents = [
        ActorType.police_1,
        ActorType.police_2,
        ActorType.police_3,
        ActorType.police_4,
        ActorType.police_5,
    ]
    # cycle through only a single spot, switch afterwards
    for i, act in enumerate(agents):
        assert tf.getActiveActor().actorType == act
        spot = gf.adjSpots(selectedPoliceSpots[i])[0]
        assert tf.getActiveSpot() == spot
        assert len(s.getAvailableCommands()) == 2  # search|arrest
        assert isinstance(s.getAvailableCommands()[1], PoliceArrest)
        s.processCmd(s.getAvailableCommands()[1])  # arrest

    assert isinstance(s.currentState, EscapeTheNight)  # level2


def test_arrest_jackLost():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)

    jackSpot = gf.populateSpot("n83")
    policeCross = gf.populateCrossing("n81")
    # place jack at reachablele spot
    ee.emit(JackPlaced.id, JackPlaced(at=jackSpot))

    ee.emit(
        PolicePlaced.id,
        PolicePlaced(PoliceActor(actorType=ActorType.police_1), at=policeCross),
    )
    ee.emit(NightAdvanced.id, NightAdvanced(1))

    s = FSM(ee, tf, gf)
    s.switchToState(CluesAndSuspicion(ee, tf, gf, lxConfig))

    assert tf.getActiveActor().actorType == ActorType.police_1

    # cycle through spots before target
    while tf.getActiveSpot() != jackSpot:
        assert len(s.getAvailableCommands()) == 2  # arrest
        assert isinstance(s.getAvailableCommands()[0], PoliceSearch)
        s.processCmd(s.getAvailableCommands()[0])  # search

    # now time to arrest
    assert tf.getActiveActor().actorType == ActorType.police_1
    assert tf.getActiveSpot() == jackSpot
    s.processCmd(s.getAvailableCommands()[1])  # arrest

    assert isinstance(s.currentState, GameEndState)


def placePolice(ee, selectedPoliceSpots):
    events = []
    events.append(
        PolicePlaced(PoliceActor(actorType=ActorType.police_1), selectedPoliceSpots[0])
    )

    events.append(
        PolicePlaced(PoliceActor(actorType=ActorType.police_2), selectedPoliceSpots[1])
    )

    events.append(
        PolicePlaced(PoliceActor(actorType=ActorType.police_3), selectedPoliceSpots[2])
    )

    events.append(
        PolicePlaced(PoliceActor(actorType=ActorType.police_4), selectedPoliceSpots[3])
    )

    events.append(
        PolicePlaced(PoliceActor(actorType=ActorType.police_5), selectedPoliceSpots[4])
    )
    for ev in events:
        ee.emit(PolicePlaced.id, ev)
