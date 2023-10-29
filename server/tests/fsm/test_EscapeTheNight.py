#
from pymitter import EventEmitter
from commands.JackCommands import MoveJackNormal

from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.JackEvent import JackMoved, JackPlaced, JackSelectedHideout
from fsm.EscapeTheNight import EscapeTheNight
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
    s.switchToState(EscapeTheNight(ee, tf, gf, lxConfig))
    # place jack somewhere
    ee.emit(JackPlaced.id, JackPlaced(random.choice(gf.getAllSpots())))

    # set goal somewhere
    ee.emit(
        JackSelectedHideout.id,
        JackSelectedHideout(at=gf.populateSpot("n83")),
    )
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
    s.switchToState(EscapeTheNight(ee, tf, gf, lxConfig))
    # place jack somewhere

    goal = gf.populateSpot("n83")
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot("n71")))  # adj to goal
    # set goal somewhere
    ee.emit(
        JackSelectedHideout.id,
        JackSelectedHideout(at=goal),
    )

    n1 = tf.getNight()
    assert n1 == 0
    # simulate jack arrived goal

    s.processCmd(MoveJackNormal(to=goal), tf.getActiveActor())
    n2 = tf.getNight()

    assert n2 - n1 == 1  # assert we're at a new night
