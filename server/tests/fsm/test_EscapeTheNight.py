#
from pymitter import EventEmitter
from commands.JackCommands import MoveJackNormal

from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType
from events.JackEvent import JackPlaced
from fsm.EscapeTheNight import EscapeTheNight
from fsm.HuntingTheMonster import HuntingTheMonster
from fsm.LevelConfig import LevelConfig
import random


def test_default():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    s = EscapeTheNight(ee, tf, gf, lxConfig)
    s.onEntry()
    # place jack somewhere
    ee.emit(JackPlaced.id, JackPlaced(random.choice(gf.getAllSpots())))

    # check jack activated
    assert tf.getActiveActor().actorType == ActorType.jack

    cmd = random.choice(s.getAvailableCommands())
    assert isinstance(cmd, MoveJackNormal)
    s.processCmd(cmd)

    # check next state
    assert isinstance(s.currentState, HuntingTheMonster)
