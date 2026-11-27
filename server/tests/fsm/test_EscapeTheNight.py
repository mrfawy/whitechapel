#
from pymitter import EventEmitter
from commands.JackCommands import DeclareEscape, MoveJackNormal

from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.JackEvent import JackMoved, JackPlaced, JackSelectedHideout
from fsm.EscapeTheNight import EscapeTheNight
from fsm.GameFSM import GameFSM
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.LevelConfig import LevelConfig
from fsm.GameEndState import GameEndState, GameStatusReason
from events.GameEvent import ActorActivated as ActorActivatedEvent
import random


def test_default():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)

    s = GameFSM(ee, tf, gf)

    # place jack somewhere
    ee.emit(JackPlaced.id, JackPlaced(random.choice(gf.getAllSpots())))


    # set goal somewhere
    ee.emit(
        JackSelectedHideout.id,
        JackSelectedHideout(at=gf.populateSpot("n83")),
    )
    s.switchToState(EscapeTheNight(ee, tf, gf, lxConfig))
    # check jack activated
    assert tf.getActiveActor().actorType == ActorType.jack

    actor = Actor(actorType=ActorType.jack)
    cmd = random.choice(s.getAvailableCommands(actor))
    assert isinstance(cmd, MoveJackNormal)
    s.processCmd(cmd, actor)

    # check next state
    assert isinstance(s.currentState, HuntingTheMonster)


def test_nightAdvance():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)

    s = GameFSM(ee, tf, gf)

    # set goal somewhere
    goal = gf.populateSpot("n83")
    ee.emit(
        JackSelectedHideout.id,
        JackSelectedHideout(at=goal),
    )
    # place jack somewhere
    for i in range(4):

        ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot("n71")))  # adj to goal
        s.switchToState(EscapeTheNight(ee, tf, gf, lxConfig))

        n1 = tf.getNight()
        assert n1 == i
        # simulate jack arrived goal

        s.processCmd(MoveJackNormal(to=goal), tf.getActiveActor())
        assert tf.getNight() == n1  # the night only ends when Jack declares (G6)
        s.processCmd(DeclareEscape(), tf.getActiveActor())
        n2 = tf.getNight()

        if i != 3:  # not last night
            assert n2 - n1 == 1  # assert we're at a new night
            # night 3 (index 2) starts with the police: the double event (G4)
            expected = HuntingTheMonster if n2 == 2 else EscapeTheNight
            assert isinstance(s.currentState, expected)
        else:
            assert s.isEndState(s.currentState) == True


def test_legal_move_query_never_changes_the_game():  # S1
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    s = GameFSM(ee, tf, gf)
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.populateSpot("n83")))
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot("n71")))
    state = EscapeTheNight(ee, tf, gf, lxConfig)
    s.currentState = state  # inspect the state without entering it
    # police on every crossing: Jack has no legal move
    for i, c in enumerate(gf.getAllCrossings()):
        tf.policeTracker._policeLoc[f"blocker_{i}"] = c
    ee.emit(ActorActivatedEvent.id, ActorActivatedEvent(ActorType.jack))
    assert state.getAvailableCommands(Actor(actorType=ActorType.jack)) == []
    assert not s.isEndState(s.currentState)  # asking did not end the game


def test_no_legal_move_at_turn_start_ends_the_game():  # S1
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    s = GameFSM(ee, tf, gf)
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.populateSpot("n83")))
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot("n71")))
    for i, c in enumerate(gf.getAllCrossings()):
        tf.policeTracker._policeLoc[f"blocker_{i}"] = c
    s.switchToState(EscapeTheNight(ee, tf, gf, lxConfig))
    assert isinstance(s.currentState, GameEndState)
    assert s.currentState.reason == GameStatusReason.JackHasNoValidMoves
