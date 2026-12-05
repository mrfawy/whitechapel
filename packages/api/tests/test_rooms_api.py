"""One game per room: a socket plays in its room, and rooms don't see each other's moves."""

import pytest

from packages.api.tests.web_moves import first, jackLoc
from whitechapel.api.rooms import Rooms


def names(received) -> list[str]:
    return [r["name"] for r in received]


def test_a_move_reaches_its_room_only(connect):
    alice, bob = connect("room-1"), connect("room-2", seed=5)
    carol = connect()
    carol.reply("gameState", "room-1")  # carol joins alice's game
    alice.received()
    bob.received()
    bobsGame = bob.state()

    move = first(alice.commands(), "MoveJackNormal")
    alice.play(move)
    assert names(carol.received()) == ["gameState"]  # the room gets the new state
    assert bob.received() == []
    assert bob.state() == bobsGame
    assert jackLoc(carol.state()) == move["to"]


def test_a_new_game_starts_afresh_in_its_room_only(connect):
    alice, bob = connect("room-1"), connect("room-2")
    bobsGame = bob.state()
    alice.play(first(alice.commands(), "MoveJackNormal"))
    alice.send("newGame", "room-1")
    assert alice.state()["night"]["current"]["normalMovesLeft"] > 0
    assert alice.state()["turn"] == "jack"
    assert bob.state() == bobsGame


def test_a_socket_that_changes_rooms_leaves_the_old_one(connect):
    alice, bob = connect("room-1"), connect("room-1")
    bob.send("newGame", "room-2")
    bob.received()
    alice.play(first(alice.commands(), "MoveJackNormal"))
    assert bob.received() == []
    assert bob.state()["id"] == "room-2"


@pytest.mark.parametrize(
    ("event", "args"),
    [
        ("gameState", ()),
        ("gameState", ("room-9",)),  # nobody started a game there
        ("commands", ()),
        ("play", ({"command": "SkipDeclare"},)),
        ("move/jack", ("n1",)),
        ("move/police", ("c1",)),
        ("search", ("n1",)),
        ("arrest", ("n1",)),
    ],
)
def test_without_a_game_the_socket_is_told_to_start_one(connect, event, args):
    player = connect()
    assert player.toasts(event, *args) == ["No game here yet: start a new game"]


def test_a_disconnected_socket_is_forgotten(server, connect):
    player = connect("room-1")
    assert len(server.rooms._joined) == 1
    player.disconnect()
    assert server.rooms._joined == {}
    assert server.rooms.find("room-1") is not None  # the game stays for whoever comes back


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_reconnected_player_finds_the_game_within_the_grace_period(server, connect, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(server, "rooms", Rooms(graceSeconds=600, clock=clock))
    player = connect("room-1")
    move = first(player.commands(), "MoveJackNormal")
    player.play(move)
    player.disconnect()  # a page refresh
    clock.now = 599
    back = connect()
    assert jackLoc(back.reply("gameState", "room-1")) == move["to"]  # the same game


def test_an_abandoned_room_closes_after_the_grace_period(server, connect, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(server, "rooms", Rooms(graceSeconds=600, clock=clock))
    connect("room-1").disconnect()
    clock.now = 600
    assert connect().toasts("gameState", "room-1") == ["No game here yet: start a new game"]
