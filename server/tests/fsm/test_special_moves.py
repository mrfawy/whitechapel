"""Coach, alley and the night-3 double event (rulebook pp. 14, 19-21; doc/rl-review.md G4)."""

import random

import numpy as np
from pymitter import EventEmitter

from commands.jack_commands import MoveJackAlley, MoveJackCoach, MoveJackNormal
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade
from events.game_events import NightAdvanced
from events.jack_events import JackKilled, JackPlaced, JackSelectedHideout
from events.level_events import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from fsm.escape_the_night import EscapeTheNight
from fsm.game_fsm import GameFSM
from fsm.hell import Hell
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.level1_state import Level1State
from fsm.level2_state import Level2State
from fsm.level3_state import Level3State
from fsm.level4_state import Level4State
from fsm.level_config import LevelConfig

JACK = Actor(actorType=ActorType.jack)


def jackTurn(start="n71", hideout="n1", coach=1, alley=1, killAt=4):
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    s = GameFSM(ee, tf, gf)
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.populateSpot(hideout)))
    ee.emit(CoachMovesIdentified.id, CoachMovesIdentified(coach))
    ee.emit(AlleyMovesIdentified.id, AlleyMovesIdentified(alley))
    ee.emit(MoveTrackSet.id, MoveTrackSet(killAt))
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot(start)))
    ee.emit(JackKilled.id, JackKilled(gf.populateSpot(start)))
    s.switchToState(EscapeTheNight(ee, tf, gf, LevelConfig(availableCoachMoves=coach, availableAlleyMoves=alley)))
    return ee, gf, tf, s


def blockAllCrossings(tf, gf):
    for i, c in enumerate(gf.getAllCrossings()):
        tf.policeTracker._policeLoc[f"blocker_{i}"] = c


def of(cmds, kind):
    return [c for c in cmds if type(c) is kind]


def test_tokens_per_night_follow_the_rulebook():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    expected = {Level1State: (3, 2), Level2State: (2, 2), Level3State: (2, 1), Level4State: (1, 1)}
    for level, (coach, alley) in expected.items():
        cfg = level(ee, tf, gf)
        cfg = cfg.initialLevelConfig if level is Level1State else cfg.levelConfig
        assert (cfg.availableCoachMoves, cfg.availableAlleyMoves) == (coach, alley)
    assert Level3State(ee, tf, gf).levelConfig.doubleEvent
    assert not Level2State(ee, tf, gf).levelConfig.doubleEvent


def test_coach_passes_police_takes_two_legs_and_one_token():
    ee, gf, tf, s = jackTurn()
    blockAllCrossings(tf, gf)
    start = tf.getJackLoc()
    cmds = s.getAvailableCommands(JACK)
    assert of(cmds, MoveJackNormal) == []  # every crossing is held by police
    legs1 = of(cmds, MoveJackCoach)
    assert legs1, "the coach ignores police"
    move0 = tf.getMove()
    s.processCmd(legs1[0], JACK)
    assert isinstance(s.currentState, EscapeTheNight)  # still Jack's turn
    assert tf.specialMoveTracker.coachLeft == 0
    legs2 = s.getAvailableCommands(JACK)
    assert legs2 and all(type(c) is MoveJackCoach for c in legs2)
    assert start not in [c.to for c in legs2] and legs1[0].to not in [c.to for c in legs2]
    s.processCmd(legs2[0], JACK)
    assert isinstance(s.currentState, HuntingTheMonster)  # police only after both legs
    assert tf.getMove() == move0 + 2  # two spaces on the move track
    assert tf.jackTracker.jackHistory[-2:] == [legs1[0].to, legs2[0].to]


def test_no_coach_without_a_token_or_with_one_move_left():
    _, _, _, s = jackTurn(coach=0)
    assert of(s.getAvailableCommands(JACK), MoveJackCoach) == []
    _, _, tf, s = jackTurn(coach=1, killAt=18)  # one move left: square 15
    assert tf.moveTracker.getMovesLeft() == 1
    assert of(s.getAvailableCommands(JACK), MoveJackCoach) == []


def test_alley_goes_to_another_circle_on_the_block():
    gf = GraphFacade()
    start = next(sp for sp in gf.getAllSpots() if len(gf.getAlleyDestinations(sp)) >= 3)
    ee, gf, tf, s = jackTurn(start=start.id)
    alleys = of(s.getAvailableCommands(JACK), MoveJackAlley)
    assert sorted(c.to.id for c in alleys) == sorted(d.id for d in gf.getAlleyDestinations(start))
    s.processCmd(alleys[0], JACK)
    assert tf.specialMoveTracker.alleyLeft == 0
    assert tf.getJackLoc() == alleys[0].to
    assert isinstance(s.currentState, HuntingTheMonster)
    _, _, _, s = jackTurn(start=start.id, alley=0)
    assert of(s.getAvailableCommands(JACK), MoveJackAlley) == []


def test_a_special_move_onto_the_hideout_does_not_end_the_night():
    gf = GraphFacade()
    start = gf.populateSpot("n71")
    hideout = gf.getAdjSpots(start)[0]
    ee, gf, tf, s = jackTurn(start="n71", hideout=hideout.id)
    leg1 = next(c for c in of(s.getAvailableCommands(JACK), MoveJackCoach) if c.to == hideout)
    s.processCmd(leg1, JACK)
    assert tf.getNight() == 0 and isinstance(s.currentState, EscapeTheNight)


def test_double_event_two_crime_scenes_police_first():
    random.seed(4)
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    s = GameFSM(ee, tf, gf)
    ee.emit(NightAdvanced.id, NightAdvanced(2))
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.populateSpot("n1")))
    lx = LevelConfig(availableCoachMoves=2, availableAlleyMoves=1, doubleEvent=True, timeOfCrimeWeights=[1, 0, 0, 0, 0])
    s.switchToState(Hell(ee, tf, gf, lx))
    first, second = tf.jackTracker.jackHistory
    assert first != second and tf.getJackLoc() == second
    assert tf.isClue(first) and tf.isClue(second)  # both are on Jack's sheet tonight
    assert tf.getMove() == 5  # killed at I and I+1: his first move is used up
    assert isinstance(s.currentState, HuntingTheMonster)  # the detectives act first
    bt = tf.beliefTracker
    assert set(np.flatnonzero(bt.locBeliefVector())) == {first.idx, second.idx}
    assert bt.p.visited[:, [first.idx, second.idx]].all()
