"""The web server's games, one per room, each behind its lock (web/rooms.py, web/room.py)."""

import threading

from commands.jack_commands import MoveJackNormal
from web.rooms import Rooms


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
    move = next(cmd for cmd in room._session.options() if isinstance(cmd, MoveJackNormal))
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
