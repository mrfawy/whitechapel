from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from fsm.EscapeTheNight import EscapeTheNight
from fsm.GameFSM import GameFSM

from fsm.Hell import Hell
from fsm.Level1State import Level1State
from fsm.LevelConfig import LevelConfig
import random


# blank level
def test_HellBootStrap_l1():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    l1Config = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)
    s = GameFSM(ee, tf, gf)
    s.switchToState(Hell(ee, tf, gf, l1Config))
    # check police placed
    assert len(tf.getAllPoliceLocations()) == 5
    # place police only on yellow
    for l in tf.getAllPoliceLocations():
        assert l in gf.getMarkedSpots_yellow()
    # check jack
    assert tf.getJackLoc()
    # jack only on red
    assert tf.getJackLoc() in gf.getMarkedSpots_red()
    # check next state
    assert isinstance(s.currentState, EscapeTheNight)


# check jack is not placed at a prior kill
def test_jack_corpseOnSideWalk():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)

    priorKills = random.sample(gf.getMarkedSpots_red(), 3)
    lxConfig = LevelConfig(
        availableCoachMoves=1, availableAlleyMoves=1, priorKillLocations=priorKills
    )
    s = Hell(ee, tf, gf, lxConfig)
    s.onEntry()

    # check jack
    assert tf.getJackLoc()
    assert (
        tf.getJackLoc() in gf.getMarkedSpots_red() and tf.getJackLoc() not in priorKills
    )


# check Police placed some according To Prior
def test_police_alarmWhistle():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    y = gf.getMarkedSpots_yellow()
    ny = [l for l in gf.gPolice.getAllLocations() if l not in y]
    assert len(y) == 7
    # sample 5 not at all yellow
    priorPolice = random.sample(ny, 5)
    lxConfig = LevelConfig(
        availableCoachMoves=1, availableAlleyMoves=1, priorPoliceLocations=priorPolice
    )
    s = Hell(ee, tf, gf, lxConfig)
    s.onEntry()
    assert len(tf.getAllPoliceLocations()) == 5
    cnt = 0
    for l in tf.getAllPoliceLocations():
        if l in priorPolice:
            cnt += 1
    assert cnt > 0
