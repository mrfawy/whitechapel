import random

import pytest
from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.tracking_facade import TrackingFacade
from fsm.escape_the_night import EscapeTheNight
from fsm.game_fsm import GameFSM
from fsm.hell import Hell
from fsm.level_config import LevelConfig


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
    for loc in tf.getAllPoliceLocations():
        assert loc in gf.getMarkedSpots_yellow()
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
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1, priorKillLocations=tuple(priorKills))
    s = Hell(ee, tf, gf, lxConfig)
    s.onEntry()

    # check jack
    assert tf.getJackLoc()
    assert tf.getJackLoc() in gf.getMarkedSpots_red() and tf.getJackLoc() not in priorKills


# check Police placed some according To Prior
def test_police_alarmWhistle():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    y = gf.getMarkedSpots_yellow()
    ny = [loc for loc in gf.gPolice.getAllLocations() if loc not in y]
    assert len(y) == 7
    # sample 5 not at all yellow
    priorPolice = random.sample(ny, 5)
    lxConfig = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1, priorPoliceLocations=tuple(priorPolice))
    s = Hell(ee, tf, gf, lxConfig)
    s.onEntry()
    assert len(tf.getAllPoliceLocations()) == 5
    cnt = 0
    for loc in tf.getAllPoliceLocations():
        if loc in priorPolice:
            cnt += 1
    assert cnt > 0


def test_later_night_police_never_share_a_crossing():  # G7
    gf = GraphFacade()
    yellow = gf.getMarkedSpots_yellow()
    for _i in range(50):
        ee = EventEmitter()
        tf = TrackingFacade(ee, gf)
        prior = random.sample(yellow, 5)  # officers ended last night on 5 yellow crossings
        lx = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1, priorPoliceLocations=tuple(prior))
        Hell(ee, tf, gf, lx).onEntry()
        locs = [loc.id for loc in tf.getAllPoliceLocations()]
        assert len(set(locs)) == 5, f"shared crossing: {locs}"
        assert set(locs) <= {loc.id for loc in yellow}


@pytest.mark.parametrize("weights,start", [([1, 0, 0, 0, 0], 4), ([0, 0, 0, 0, 1], 0)])
def test_time_of_the_crime_follows_the_weights(weights, start):  # G5
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    lx = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1, timeOfCrimeWeights=tuple(weights))
    Hell(ee, tf, gf, lx).onEntry()
    assert tf.moveTracker.startMove == start
