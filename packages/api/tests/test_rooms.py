"""The web server's games, one per room, each behind its lock (api/rooms.py, api/room.py)."""

import threading

from whitechapel.api.command_json import commandFromJson
from whitechapel.api.rooms import Rooms
from whitechapel.env.components.graph.graph_facade import GraphFacade


def test_a_room_keeps_its_game_and_its_lock_across_new_games():
    rooms = Rooms()
    assert rooms.find("a") is None
    room = rooms.newGame("a")
    assert rooms.find("a") is room and rooms.find("b") is None
    lock, state = room.lock, room.state()
    assert rooms.newGame("a") is room and room.lock is lock
    assert room.state()["id"] == state["id"] == "a"


def test_a_socket_plays_in_the_room_it_joined_last():
    rooms = Rooms()
    a, b = rooms.newGame("a"), rooms.newGame("b")
    assert rooms.of("s1") is None
    assert rooms.join("s1", "a") is None
    assert rooms.of("s1") is a
    assert rooms.join("s1", "a") is None  # already there
    assert rooms.join("s1", "b") == "a"  # left a
    assert rooms.of("s1") is b
    rooms.leave("s1")
    assert rooms.of("s1") is None
    rooms.leave("s1")  # twice: nothing happens


def test_a_room_plays_one_command_at_a_time():
    room = Rooms().newGame("a")
    move = commandFromJson(next(c for c in room.commands() if c["command"] == "MoveJackNormal"), GraphFacade())
    results: list[list[str] | None] = []
    start = threading.Barrier(8)

    def playIt():
        start.wait()
        results.append(room.play(lambda session: move))

    threads = [threading.Thread(target=playIt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count([]) == 1  # one thread moved Jack; the others found it was the police's turn
    assert all(r for r in results if r != [])
    assert room.state()["turn"] == "Police-1"


def test_a_room_ignores_a_command_it_was_not_given():
    room = Rooms().newGame("a")
    state = room.state()
    assert room.play(lambda session: None) is None
    assert room.state() == state


# ---------- closing abandoned rooms ----------


class FakeClock:
    """Seconds that pass only when a test says so."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def roomsWithClock(grace: float = 600) -> tuple[Rooms, FakeClock]:
    clock = FakeClock()
    return Rooms(graceSeconds=grace, clock=clock), clock


def test_an_emptied_room_keeps_its_game_through_the_grace_period():  # a refresh, a dropped connection
    rooms, clock = roomsWithClock()
    room = rooms.newGame("a")
    rooms.join("s1", "a")
    rooms.leave("s1")
    clock.now = 599
    assert rooms.find("a") is room
    rooms.join("s2", "a")  # back, under a new socket
    clock.now = 10_000
    assert rooms.find("a") is room  # someone is in it: it stays, however long


def test_a_room_nobody_is_in_closes_after_the_grace_period():
    rooms, clock = roomsWithClock()
    rooms.newGame("a")
    rooms.join("s1", "a")
    rooms.leave("s1")
    clock.now = 600
    assert rooms.find("a") is None and len(rooms) == 0


def test_a_room_stays_open_while_anyone_is_in_it():
    rooms, clock = roomsWithClock()
    room = rooms.newGame("a")
    rooms.join("s1", "a")
    rooms.join("s2", "a")
    rooms.leave("s1")
    clock.now = 10_000
    assert rooms.find("a") is room


def test_leaving_for_another_room_starts_the_old_ones_grace_period():
    rooms, clock = roomsWithClock()
    rooms.newGame("a")
    rooms.join("s1", "a")
    clock.now = 100
    rooms.newGame("b")
    rooms.join("s1", "b")
    clock.now = 699
    assert rooms.find("a") is not None
    clock.now = 700
    assert rooms.find("a") is None and rooms.find("b") is not None


def test_a_game_started_but_never_joined_closes_too():
    rooms, clock = roomsWithClock()
    rooms.newGame("a")
    clock.now = 600
    assert rooms.find("a") is None


def test_a_new_game_in_a_closed_room_starts_afresh():
    rooms, clock = roomsWithClock()
    old = rooms.newGame("a")
    clock.now = 600
    new = rooms.newGame("a")
    assert new is not old and rooms.find("a") is new
