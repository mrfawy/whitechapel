"""Declaring escape is Jack's decision (rulebook pp. 16, 18-19)."""

import numpy as np

from packages.env.tests.fsm.test_special_moves import JACK, jackTurn
from whitechapel.env.commands.jack_commands import DeclareEscape, JackMove, MoveJackCoach, MoveJackNormal, SkipDeclare
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.testing.spots import neighbouringSpots

START = "n71"


def hideoutNextTo(start=START):
    graphFacade = GraphFacade()
    return neighbouringSpots(graphFacade.spot(start))[0]


def stepOnto(s, hideout, kind: type[JackMove] = MoveJackNormal):
    command = next(c for c in s.getAvailableCommands(JACK) if type(c) is kind and c.to == hideout)
    s.processCmd(command, JACK)


def test_normal_move_onto_the_hideout_offers_declare_or_silence():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h)
    commands = s.getAvailableCommands(JACK)
    assert [type(c) for c in commands] == [DeclareEscape, SkipDeclare]
    assert trackingFacade.night() == 0 and isinstance(s.currentState, EscapeTheNight)


def test_declaring_ends_the_night_and_narrows_the_hideout():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h)
    s.processCmd(DeclareEscape(), JACK)
    assert trackingFacade.night() == 1
    hb = trackingFacade.belief.hideoutBelief()
    assert hb[h.idx] > 0
    assert set(np.flatnonzero(hb > 0.01)) <= {a.idx for a in neighbouringSpots(GraphFacade().spot(START))}


def test_staying_silent_ends_the_turn_and_reveals_nothing():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id)
    before = trackingFacade.belief.hideoutBelief()
    stepOnto(s, h)
    s.processCmd(SkipDeclare(), JACK)
    assert trackingFacade.night() == 0
    assert isinstance(s.currentState, HuntingTheMonster)  # the police play on
    np.testing.assert_allclose(trackingFacade.belief.hideoutBelief(), before)


def test_no_declare_after_a_special_move_onto_the_hideout():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id)
    stepOnto(s, h, MoveJackCoach)
    assert not any(isinstance(c, (DeclareEscape, SkipDeclare)) for c in s.getAvailableCommands(JACK))


def test_last_move_onto_the_hideout_can_still_be_declared():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id, killAt=18)  # one move left
    stepOnto(s, h)
    assert trackingFacade.movesLeft() == 0
    s.processCmd(DeclareEscape(), JACK)
    assert trackingFacade.night() == 1


def test_out_of_moves_without_declaring_loses_at_once():
    h = hideoutNextTo()
    _, _, trackingFacade, s = jackTurn(start=START, hideout=h.id, killAt=18)
    stepOnto(s, h)
    s.processCmd(SkipDeclare(), JACK)
    assert isinstance(s.currentState, GameEndState)  # no police turn first
    assert s.currentState.end is GameEnd.jackStuck
    _, graphFacade, trackingFacade, s = jackTurn(start=START, hideout="n1", killAt=18)
    away = next(c for c in s.getAvailableCommands(JACK) if type(c) is MoveJackNormal)
    s.processCmd(away, JACK)
    assert isinstance(s.currentState, GameEndState)
