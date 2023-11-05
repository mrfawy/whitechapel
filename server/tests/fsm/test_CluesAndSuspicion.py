from pymitter import EventEmitter
from commands.PoliceCommands import PoliceActor, PoliceArrest, PoliceSearch
from components.track.ActiveActorTracker import Actor

import fsm.CluesAndSuspicion as cl
import fsm.EscapeTheNight as es
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType, NightAdvanced
from events.JackEvent import JackPlaced
from events.LevelEvent import MoveTrackSet
from events.PoliceEvent import PolicePlaced
from fsm.GameEndState import GameEndState
from fsm.GameFSM import GameFSM
from fsm.LevelConfig import LevelConfig


def cycleAllSearchSpots(night,move):
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    selectedPoliceSpots = GraphFacade().getMarkedSpots_yellow()[:5]
    placePolice(ee, selectedPoliceSpots)
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot("n71")))

    # set night==1
    ee.emit(NightAdvanced.id, NightAdvanced(night))
    ee.emit(MoveTrackSet.id, MoveTrackSet(move))  # last move
    s = GameFSM(ee, tf, gf)
    s.switchToState(cl.CluesAndSuspicion(ee, tf, gf, lxConfig))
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
        actor = Actor(actorType=act)
        for spot in gf.adjSpots(selectedPoliceSpots[i]):
            assert tf.getActiveSpot() == spot
            assert len(s.getAvailableCommands(actor)) == 2  # search|arrest
            assert isinstance(s.getAvailableCommands(actor)[0], PoliceSearch)
            s.processCmd(s.getAvailableCommands(actor)[0], actor)  # search

    return s


def test_search():
    s = cycleAllSearchSpots(1,4)
    assert isinstance(s.currentState, es.EscapeTheNight)




def test_arrest_nojack():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    selectedPoliceSpots = GraphFacade().getMarkedSpots_yellow()[:5]
    placePolice(ee, selectedPoliceSpots)
    # set night==1
    ee.emit(NightAdvanced.id, NightAdvanced(1))

    s = GameFSM(ee, tf, gf)
    s.switchToState(cl.CluesAndSuspicion(ee, tf, gf, lxConfig))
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
        actor = Actor(actorType=act)
        spot = gf.adjSpots(selectedPoliceSpots[i])[0]
        assert tf.getActiveSpot() == spot
        assert len(s.getAvailableCommands(actor)) == 2  # search|arrest
        assert isinstance(s.getAvailableCommands(actor)[1], PoliceArrest)
        s.processCmd(s.getAvailableCommands(actor)[1], actor)  # arrest

    assert isinstance(s.currentState, es.EscapeTheNight)  # level2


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

    s = GameFSM(ee, tf, gf)
    s.switchToState(cl.CluesAndSuspicion(ee, tf, gf, lxConfig))

    assert tf.getActiveActor().actorType == ActorType.police_1

    actor = Actor(actorType=ActorType.police_1)
    # cycle through spots before target
    while tf.getActiveSpot() != jackSpot:
        assert len(s.getAvailableCommands(actor)) == 2  # arrest
        assert isinstance(s.getAvailableCommands(actor)[0], PoliceSearch)
        s.processCmd(s.getAvailableCommands(actor)[0], actor)  # search

    # now time to arrest
    assert tf.getActiveActor().actorType == ActorType.police_1
    actor = Actor(actorType=ActorType.police_1)
    assert tf.getActiveSpot() == jackSpot
    s.processCmd(s.getAvailableCommands(actor)[1], actor)  # arrest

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
