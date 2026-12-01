#
import random

from pymitter import EventEmitter

from commands.jack_commands import DeclareEscape, MoveJackNormal
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade
from events.game_events import ActorActivated as ActorActivatedEvent
from events.jack_events import JackPlaced, JackSelectedHideout
from fsm.escape_the_night import EscapeTheNight
from fsm.game_end_state import GameEndState
from fsm.game_fsm import GameFSM
from fsm.game_status_reason import GameStatusReason
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.level_config import LevelConfig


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
            assert s.isEndState(s.currentState)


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
