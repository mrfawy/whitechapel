"""SpecialMoveTracker: Jack's coach and alley tokens tonight (rulebook pp. 19-20)."""

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.jack_tokens import JackTokens
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.special_move_tracker import SpecialMoveTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import JackMoved
from whitechapel.env.events.level_events import AlleyMovesIdentified, CoachMovesIdentified

SPOT = GraphFacade().spot("n83")


def tracker(coach: int = 2, alley: int = 2) -> tuple[EventEmitter, SpecialMoveTracker]:
    events = EventEmitter()
    sm = SpecialMoveTracker(events)
    emit(events, CoachMovesIdentified(coach))
    emit(events, AlleyMovesIdentified(alley))
    return events, sm


def test_the_night_hands_out_the_tokens():
    _, sm = tracker(coach=3, alley=1)
    assert (sm.coachLeft, sm.alleyLeft) == (3, 1)
    assert not sm.coachInProgress and sm.lastMoveKind is None


def test_a_normal_move_uses_no_token():
    events, sm = tracker()
    emit(events, JackMoved(SPOT, MoveKind.normal))
    assert (sm.coachLeft, sm.alleyLeft) == (2, 2) and sm.lastMoveKind == MoveKind.normal


def test_an_alley_uses_an_alley_token():
    events, sm = tracker()
    emit(events, JackMoved(SPOT, MoveKind.alley))
    assert (sm.coachLeft, sm.alleyLeft) == (2, 1) and sm.lastMoveKind == MoveKind.alley


def test_a_coach_is_two_legs_for_one_token():
    events, sm = tracker()
    emit(events, JackMoved(SPOT, MoveKind.coach))
    assert sm.coachLeft == 1 and sm.coachInProgress
    emit(events, JackMoved(SPOT, MoveKind.coach, secondCoachLeg=True))
    assert sm.coachLeft == 1 and not sm.coachInProgress
    emit(events, JackMoved(SPOT, MoveKind.coach))
    assert sm.coachLeft == 0 and sm.coachInProgress


def test_a_new_night_clears_the_last_move_and_an_unfinished_coach():
    events, sm = tracker()
    emit(events, JackMoved(SPOT, MoveKind.coach))
    emit(events, NightAdvanced(1))
    assert not sm.coachInProgress and sm.lastMoveKind is None


def test_a_coach_needs_a_token_and_moves_for_both_legs():  # rulebook p. 19
    assert JackTokens(coach=1, alley=0, movesLeft=2).canTakeCoach
    assert not JackTokens(coach=1, alley=0, movesLeft=1).canTakeCoach  # one move left: no second leg
    assert not JackTokens(coach=0, alley=1, movesLeft=9).canTakeCoach
    assert JackTokens(coach=0, alley=1, movesLeft=1).canTakeAlley and not JackTokens(0, 0, 9).canTakeAlley
