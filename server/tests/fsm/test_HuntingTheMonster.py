from pymitter import EventEmitter
from commands.PoliceCommands import MovePolice, PoliceActor

from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.PoliceEvent import PolicePlaced
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.GameFSM import GameFSM
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.LevelConfig import LevelConfig
import random


def test_default():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)

    s = GameFSM(ee, tf, gf)
    s.switchToState(HuntingTheMonster(ee, tf, gf, lxConfig))

    # place police somewhere
    placePolice(ee)
    # check police activated in turn
    for x in [
        ActorType.police_1,
        ActorType.police_2,
        ActorType.police_3,
        ActorType.police_4,
    ]:
        assert tf.getActiveActor().actorType == x
        actor = Actor(actorType=x)
        cmd = random.choice(s.getAvailableCommands(actor))
        assert isinstance(cmd, MovePolice)
        s.processCmd(cmd, actor)

    # check next state
    assert tf.getActiveActor().actorType == ActorType.police_5
    actor = Actor(actorType=ActorType.police_5)
    cmd = random.choice(s.getAvailableCommands(actor))
    assert isinstance(cmd, MovePolice)
    s.processCmd(cmd, actor)
    assert isinstance(s.currentState, CluesAndSuspicion)


def placePolice(ee):
    selectedPoliceSpots = random.sample(GraphFacade().gPolice.getAllLocations(), 5)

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


def test_officers_may_stay_put():  # G1: rulebook p. 16, move 0, 1 or 2 crossings
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    s = GameFSM(ee, tf, gf)
    s.switchToState(HuntingTheMonster(ee, tf, gf, LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)))
    placePolice(ee)
    for _ in range(5):
        actor = tf.getActiveActor()
        here = tf.getPoliceLocation(actor)
        stay = [c for c in s.getAvailableCommands(actor) if c.to == here]
        assert stay, f"{actor.actorType} can't stay on {here.id}"
        s.processCmd(stay[0], actor)
    assert isinstance(s.currentState, CluesAndSuspicion)


def test_no_listener_buildup_across_rounds():  # S9
    from events.PoliceEvent import PoliceMoved

    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    s = GameFSM(ee, tf, gf)
    lx = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    placePolice(ee)
    counts = []
    for _ in range(3):
        s.switchToState(HuntingTheMonster(ee, tf, gf, lx))
        for _ in range(5):
            actor = tf.getActiveActor()
            s.processCmd(random.choice(s.getAvailableCommands(actor)), actor)
        counts.append(len(ee.listeners(PoliceMoved.id)))
    assert counts[0] == counts[1] == counts[2]
