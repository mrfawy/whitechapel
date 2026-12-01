"""The four nights, each started by NightStart from the table of nights
(components/track/nights.py; rulebook pp. 10-12, 19-21)."""

import pytest
from pymitter import EventEmitter

from commands.jack_commands import DeclareEscape
from components.graph.graph_facade import GraphFacade
from components.track.nights import NIGHTS
from components.track.tracking_facade import TrackingFacade
from events.jack_events import JackSelectedHideout
from fsm.escape_the_night import EscapeTheNight
from fsm.game_end_state import GameEndState
from fsm.game_fsm import GameFSM
from fsm.game_options import GameOptions
from fsm.game_status_reason import GameStatusReason
from fsm.hell import Hell
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.night_start import NightStart
from game import Game
from tests.bounded import steps


def jackGoesHome(game: Game):
    """Play on, Jack walking home and declaring, the police doing the first legal
    thing, until the night ends."""
    tf = game.trackingFacade
    night = tf.getNight()
    for _ in steps():
        if tf.getNight() != night or game.fsm.isEndState(game.fsm.currentState):
            return
        actor = tf.getActiveActor()
        cmds = game.fsm.getAvailableCommands(actor)
        if isinstance(game.fsm.currentState, EscapeTheNight):
            goal = tf.getJackGoal()
            declare = [c for c in cmds if isinstance(c, DeclareEscape)]
            cmd = declare[0] if declare else min(cmds, key=lambda c: game.graphFacade.dist(c.to, goal))
        else:
            cmd = cmds[0]
        game.fsm.processCmd(cmd, actor)


@pytest.mark.parametrize("night", range(4))
def test_each_night_gets_its_tokens_from_the_table(night):
    ee = EventEmitter()
    gf = GraphFacade()
    rules = NightStart(ee, TrackingFacade(ee, gf), gf, night, GameOptions()).levelConfig
    assert rules.availableCoachMoves == NIGHTS[night].coachMoves
    assert rules.availableAlleyMoves == NIGHTS[night].alleyMoves
    assert rules.doubleEvent == (night == 2)


def test_a_night_start_goes_straight_on_to_the_setup():
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    fsm = GameFSM(ee, tf, gf, GameOptions(setupEntered=True))
    fsm.switchToState(NightStart(ee, tf, gf, 1, GameOptions(setupEntered=True)))
    assert tf.getNight() == 1 and isinstance(fsm.currentState, Hell)


def test_only_the_first_night_chooses_the_hideout():
    hideouts = []
    game = Game()
    game.ee.on(JackSelectedHideout.id, hideouts.append)
    first = game.trackingFacade.getJackGoal()
    assert first is not None
    jackGoesHome(game)
    assert game.trackingFacade.getNight() == 1
    assert hideouts == [] and game.trackingFacade.getJackGoal() == first


def test_the_nights_follow_one_another_and_jack_wins_after_the_last():
    game = Game()
    tf = game.trackingFacade
    seen = []
    for _ in range(4):
        if game.fsm.isEndState(game.fsm.currentState):
            break
        night = tf.getNight()
        seen.append(night)
        # each night starts with its tokens and, on night 3, with the police
        rules = game.fsm.currentState.levelConfig
        assert (tf.coachLeft(), tf.alleyLeft()) == (NIGHTS[night].coachMoves, NIGHTS[night].alleyMoves)
        assert rules.priorKillLocations == tuple(tf.priorKills()[: -1 - rules.doubleEvent])
        expected = HuntingTheMonster if NIGHTS[night].doubleEvent else EscapeTheNight
        assert isinstance(game.fsm.currentState, expected)
        jackGoesHome(game)
    state = game.fsm.currentState  # this seeded game (tests/fsm/conftest.py) goes the distance
    assert seen == [0, 1, 2, 3]
    assert isinstance(state, GameEndState) and state.jackWon
    assert state.reason == GameStatusReason.JackArrivedHideout


def test_the_double_event_has_two_crime_scenes():
    game = Game()
    for _ in range(2):
        jackGoesHome(game)
    tf = game.trackingFacade
    assert tf.getNight() == 2  # this seeded game reaches night 3
    first, second = tf.publicRecord.crimeScenesTonight
    assert first != second and tf.getJackLoc() == second


def test_nothing_comes_after_the_end():
    game = Game()
    end = game.fsm.gameEnd(False, GameStatusReason.JackArrested)
    game.fsm.switchToState(end)
    with pytest.raises(RuntimeError, match="the game is over"):
        game.fsm.switchToState(NightStart(game.ee, game.trackingFacade, game.graphFacade, 1, GameOptions()))
    assert game.fsm.currentState is end
