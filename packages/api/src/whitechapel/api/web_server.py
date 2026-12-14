from dataclasses import dataclass

from flask import Flask
from flask_socketio import SocketIO

from whitechapel.api.game_server import GameServer
from whitechapel.api.rooms import Rooms
from whitechapel.env.components.graph.graph_facade import GraphFacade


@dataclass(frozen=True)
class WebServer:
    """The Flask app, its SocketIO server and the game server's rooms (api/app.py)."""

    app: Flask
    socketio: SocketIO
    rooms: Rooms

    @classmethod
    def create(cls, rooms: Rooms | None = None) -> "WebServer":
        """A server with its own rooms (new ones unless given), on the one board."""
        app = Flask(__name__)
        app.add_url_rule("/", "index", lambda: "hello")
        socketio = SocketIO(app, cors_allowed_origins="*")
        rooms = rooms if rooms is not None else Rooms()
        GameServer(rooms, GraphFacade()).register(socketio)
        return cls(app, socketio, rooms)
