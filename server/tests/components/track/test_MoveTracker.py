"""Move track V IV III II I | 1..15 (indices 0..19), doc/rl-review.md G5."""

import pytest
from pymitter import EventEmitter

from components.track.MoveTracker import MoveTracker
from events.JackEvent import JackHasNoValidMoves, MoveAdvanced
from events.LevelEvent import MoveTrackSet


@pytest.mark.parametrize("killAt,moves", [(4, 15), (3, 16), (0, 19)])  # I, II, V
def test_moves_allowed_after_the_kill(killAt, moves):
    ee = EventEmitter()
    mt = MoveTracker(ee)
    out = []
    ee.on(JackHasNoValidMoves.id, lambda ev: out.append(True))
    ee.emit(MoveTrackSet.id, MoveTrackSet(idx=killAt))
    assert mt.getMovesLeft() == moves
    for i in range(moves):
        assert not out, f"out of moves after only {i} moves"
        ee.emit(MoveAdvanced.id, MoveAdvanced())
    assert out == [True]  # the last move used square 15 without reaching home
    assert mt.getMovesLeft() == 0
