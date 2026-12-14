"""The web server's sockets (api/app.py)."""

import random

import pytest

from packages.api.tests.socket_player import SocketPlayer
from whitechapel.api.rooms import Rooms
from whitechapel.api.web_server import WebServer


@pytest.fixture
def rooms() -> Rooms:
    """The server's rooms (a test module may give its own)."""
    return Rooms()


@pytest.fixture
def server(rooms: Rooms) -> WebServer:
    """A server of its own: no games left from another test."""
    return WebServer.create(rooms)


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
