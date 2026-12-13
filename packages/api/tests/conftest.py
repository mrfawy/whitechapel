"""The web server's sockets (api/app.py)."""

import random

import pytest

from packages.api.tests.socket_player import SocketPlayer
from whitechapel.api import app
from whitechapel.api.rooms import Rooms


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(app, "rooms", Rooms())  # no games left from another test
    return app


@pytest.fixture
def connect(server):
    """Connect a socket; with a room id, it starts a game there (seeded: the
    session draws its game's seed from Python's random)."""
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
