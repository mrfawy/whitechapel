"""A room nobody is in keeps its game for a grace period (api/rooms.py), over the sockets."""

import pytest

from packages.api.tests.web_moves import first, jackLoc
from whitechapel.api.rooms import Rooms


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def rooms(clock: FakeClock) -> Rooms:
    """Rooms on the test's clock."""
    return Rooms(graceSeconds=600, clock=clock)


def test_a_reconnected_player_finds_the_game_within_the_grace_period(connect, clock):
    player = connect("room-1")
    move = first(player.commands(), "MoveJackNormal")
    player.play(move)
    player.disconnect()  # a page refresh
    clock.now = 599
    back = connect()
    assert jackLoc(back.reply("gameState", "room-1")) == move["to"]  # the same game


def test_an_abandoned_room_closes_after_the_grace_period(connect, clock):
    connect("room-1").disconnect()
    clock.now = 600
    assert connect().toasts("gameState", "room-1") == ["No game here yet: start a new game"]
