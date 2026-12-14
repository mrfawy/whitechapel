"""NightTracker: which of the four nights it is."""

from pymitter import EventEmitter

from whitechapel.env.components.track.night_tracker import NightTracker
from whitechapel.env.components.track.nights import LAST_NIGHT
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced


def test_the_game_starts_on_night_0_and_ends_on_the_last():
    events = EventEmitter()
    nt = NightTracker(events)
    assert nt.currentNight == 0 and not nt.isLastNight()
    for night in range(1, LAST_NIGHT + 1):
        emit(events, NightAdvanced(night))
        assert nt.currentNight == night
        assert nt.isLastNight() == (night == LAST_NIGHT)
    assert LAST_NIGHT == 3
