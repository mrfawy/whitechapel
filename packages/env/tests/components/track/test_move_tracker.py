"""Move track V IV III II I | 1..15 (indices 0..19), doc/rl-review.md G5."""

import pytest
from pymitter import EventEmitter

from whitechapel.env.components.track.move_tracker import MoveTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import MoveAdvanced
from whitechapel.env.events.level_events import MoveTrackSet


@pytest.mark.parametrize("killAt,moves", [(4, 15), (3, 16), (0, 19)])  # I, II, V
def test_moves_allowed_after_the_kill(killAt, moves):
    ee = EventEmitter()
    mt = MoveTracker(ee)
    emit(ee, MoveTrackSet(idx=killAt))
    assert mt.getMovesLeft() == moves
    for i in range(moves):
        assert mt.getMovesLeft() == moves - i
        emit(ee, MoveAdvanced())
    assert mt.getMovesLeft() == 0  # square 15 used (losing is decided in EscapeTheNight)
