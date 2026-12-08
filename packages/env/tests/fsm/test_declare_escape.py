"""Declaring escape is Jack's decision (rulebook pp. 16, 18-19; doc/rl-review.md G6)."""

import numpy as np

from packages.env.tests.fsm.test_special_moves import JACK, jackTurn
from packages.env.tests.jack_moves import JackMove
from whitechapel.env.commands.jack_commands import DeclareEscape, MoveJackCoach, MoveJackNormal, SkipDeclare
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_status_reason import GameStatusReason
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster

START = "n71"


def hideoutNextTo(start=START):
    gf = GraphFacade()
    return gf.getAdjSpots(gf.spot(start))[0]


def stepOnto(s, hideout, kind: type[JackMove] = MoveJackNormal):
    cmd = next(c for c in s.getAvailableCommands(JACK) if type(c) is kind and c.to == hideout)
    s.processCmd(cmd, JACK)


def test_normal_move_onto_the_hideout_offers_declare_or_silence():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h)
    cmds = s.getAvailableCommands(JACK)
    assert [type(c) for c in cmds] == [DeclareEscape, SkipDeclare]
    assert tf.getNight() == 0 and isinstance(s.currentState, EscapeTheNight)


def test_declaring_ends_the_night_and_narrows_the_hideout():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h)
    s.processCmd(DeclareEscape(), JACK)
    assert tf.getNight() == 1
    hb = tf.belief.hideoutBeliefVector()
    assert hb[h.idx] > 0
    assert set(np.flatnonzero(hb > 0.01)) <= {a.idx for a in GraphFacade().getAdjSpots(GraphFacade().spot(START))}


def test_staying_silent_ends_the_turn_and_reveals_nothing():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id)
    before = tf.belief.hideoutBeliefVector()
    stepOnto(s, h)
    s.processCmd(SkipDeclare(), JACK)
    assert tf.getNight() == 0
    assert isinstance(s.currentState, HuntingTheMonster)  # the police play on
    np.testing.assert_allclose(tf.belief.hideoutBeliefVector(), before)


def test_no_declare_after_a_special_move_onto_the_hideout():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h, MoveJackCoach)
    assert not any(isinstance(c, (DeclareEscape, SkipDeclare)) for c in s.getAvailableCommands(JACK))


def test_last_move_onto_the_hideout_can_still_be_declared():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id, killAt=18)  # one move left
    stepOnto(s, h)
    assert tf.movesLeft() == 0
    s.processCmd(DeclareEscape(), JACK)
    assert tf.getNight() == 1


def test_out_of_moves_without_declaring_loses_at_once():
    h = hideoutNextTo()
    _, _, tf, s = jackTurn(start=START, hideout=h.id, killAt=18)
    stepOnto(s, h)
    s.processCmd(SkipDeclare(), JACK)
    assert isinstance(s.currentState, GameEndState)  # no police turn first
    assert s.currentState.reason == GameStatusReason.JackHasNoValidMoves
    _, gf, tf, s = jackTurn(start=START, hideout="n1", killAt=18)
    away = next(c for c in s.getAvailableCommands(JACK) if type(c) is MoveJackNormal)
    s.processCmd(away, JACK)
    assert isinstance(s.currentState, GameEndState)
