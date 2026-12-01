"""The web server's sockets (app.py). These tests need the server dependency
group (make test has it); without Flask-SocketIO they are skipped."""

import random

import pytest

from tests.web.socket_player import SocketPlayer
from web.rooms import Rooms


@pytest.fixture
def server(monkeypatch):
    pytest.importorskip("flask_socketio")
    import app

    monkeypatch.setattr(app, "rooms", Rooms())  # no games left from another test
    return app


@pytest.fixture
def connect(server):
    """Connect a socket; with a room id, it starts a game there (seeded: the
    setup is drawn from Python's random)."""
    players: list[SocketPlayer] = []

    def connect(roomId: str | None = None, seed: int = 3) -> SocketPlayer:
        player = SocketPlayer(server)
        players.append(player)
        if roomId is not None:
            random.seed(seed)
            player.send("newGame", roomId)
        return player

    yield connect
    for player in players:
        player.disconnect()


@pytest.fixture
def player(connect) -> SocketPlayer:
    """A socket playing in room-1, its game just started."""
    return connect("room-1")
