import logging
from collections.abc import Callable
from itertools import islice
from typing import Any, cast

import networkx as nx
from flask import request
from flask_socketio import SocketIO, emit, join_room, leave_room
from networkx.algorithms.flow import shortest_augmenting_path

from whitechapel.api.command_json import commandFromJson
from whitechapel.api.graph_json import graphJson, pathJson
from whitechapel.api.rooms import Rooms
from whitechapel.api.shortest_paths import allShortestPaths
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import MoveJackNormal
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.play.session import Session

log = logging.getLogger(__name__)

NO_GAME = "No game here yet: start a new game"


class GameServer:
    """The socket events (api/app.py), each a method over the server's rooms
    and the one board, the same in every game. `register` hands them to a
    SocketIO server under the event names the web client sends."""

    def __init__(self, rooms: Rooms, board: GraphFacade):
        self.rooms, self.board = rooms, board

    def register(self, socketio: SocketIO) -> None:
        events: dict[str, Callable[..., None]] = {
            "connect": self.connected,
            "disconnect": self.disconnected,
            "newGame": self.newGame,
            "gameState": self.gameState,
            "commands": self.commands,
            "play": self.playCommand,
            "move/jack": self.moveJack,
            "move/police": self.movePolice,
            "search": self.search,
            "arrest": self.arrest,
            "board": self.boardGraph,
            "board/police": self.policeGraph,
            "board/jack": self.jackGraph,
            "degree": self.degreeJack,
            "path/shortest": self.shortestPaths,
            "path/simple": self.simplePaths,
            "mincut": self.minimumCut,
            "alley": self.alleySpots,
        }
        for name, handler in events.items():
            socketio.on_event(name, handler)

    # ---------- connections and games ----------

    def connected(self) -> None:
        log.info("client connected")

    def disconnected(self) -> None:
        self.rooms.leave(_socketId())
        log.info("client disconnected")

    def newGame(self, roomId: str) -> None:
        self.rooms.newGame(roomId)
        self._enter(roomId)
        emit("state/changed", to=roomId)
        emit("notify/toast", "Starting new game!", to=roomId)

    def gameState(self, roomId: str | None = None) -> None:
        """The game's state, to the whole room. A room id joins that room's game
        (none: the socket's own)."""
        room = self.rooms.find(roomId) if roomId is not None else self.rooms.of(_socketId())
        if room is None:
            _toast(NO_GAME)
            return
        self._enter(room.id)
        emit("gameState", room.state(), to=room.id)

    def commands(self) -> None:
        """The legal commands of whoever acts now, as `play` takes them (empty when the game is over)."""
        room = self.rooms.of(_socketId())
        if room is None:
            _toast(NO_GAME)
            return
        emit("commands", room.commands())

    # ---------- moves ----------

    def playCommand(self, payload: object) -> None:
        """Any legal move, named as in api/command_json.py."""
        self._play(lambda session: commandFromJson(payload, self.board))

    def moveJack(self, spotId: str) -> None:
        """Jack's normal move."""
        self._playIf(lambda phase: phase.jackActs, lambda session: MoveJackNormal(to=self.board.spot(spotId)))

    def movePolice(self, crossId: str) -> None:
        """The move of the officer whose turn it is."""
        self._playIf(
            lambda phase: phase == TurnPhase.policeMove,
            lambda session: MovePolice(_officer(session), to=self.board.crossing(crossId)),
        )

    def search(self, spotId: str) -> None:
        """A search by the officer whose turn it is."""
        self._playIf(
            lambda phase: phase.officerChecks,
            lambda session: PoliceSearch(_officer(session), at=self.board.spot(spotId)),
        )

    def arrest(self, spotId: str) -> None:
        """An arrest by the officer whose turn it is."""
        self._playIf(
            lambda phase: phase.officerChecks,
            lambda session: PoliceArrest(_officer(session), at=self.board.spot(spotId)),
        )

    # ---------- the board ----------

    def boardGraph(self) -> None:
        emit("board", graphJson(self.board.boardGraph(), withPoints=True))

    def policeGraph(self) -> None:
        emit("board/police", graphJson(self.board.policeGraph()))

    def jackGraph(self) -> None:
        emit("board/jack", graphJson(self.board.jackGraph()))

    def degreeJack(self) -> None:
        degrees = sorted(self.board.jackGraph().degree(), key=lambda nodeDegree: nodeDegree[1], reverse=True)
        emit("degree", [{"node": node, "degree": degree} for node, degree in degrees])

    def shortestPaths(self, source: str, target: str) -> None:
        board = self.board
        paths = allShortestPaths(board.boardGraph(), board.jackGraph(), board.policeGraph(), source, target)
        emit("path/shortest", [pathJson(path) for path in paths])

    def simplePaths(self, source: str, target: str, cutoff) -> None:
        """The first `cutoff` shortest simple paths between two spots."""
        paths = islice(nx.shortest_simple_paths(self.board.jackGraph(), source, target), int(cutoff))
        emit("path/simple", [pathJson(path) for path in paths])

    def minimumCut(self, source: str, target: str) -> None:
        cut = nx.minimum_node_cut(self.board.jackGraph(), source, target, flow_func=shortest_augmenting_path)
        emit("mincut", {"source": source, "target": target, "nodes": list(cut)})

    def alleySpots(self, spotId: str) -> None:
        alley = [spot.id for spot in self.board.alleyDestinations(self.board.spot(spotId))]
        emit("alley", {"source": [spotId], "alley": alley})

    # ---------- helpers ----------

    def _enter(self, roomId: str) -> None:
        """The socket plays in this room from now on (and hears its broadcasts, not another's)."""
        left = self.rooms.join(_socketId(), roomId)
        if left is not None:
            leave_room(left)
        join_room(roomId)

    def _play(self, command: Callable[[Session], Command | None]) -> None:
        """Play the command `command` builds from the socket's game (None: not now,
        nothing is said). Played: the room gets the new state; refused: the sender
        gets a toast saying why."""
        room = self.rooms.of(_socketId())
        if room is None:
            _toast(NO_GAME)
            return
        try:
            refused = room.play(command)
        except ValueError as e:  # the client named no such command, spot or crossing
            refused = [f"not a legal move now: {e}"]
        if refused is None:
            return
        if refused:
            _toast(refused[0])
            return
        emit("gameState", room.state(), to=room.id)

    def _playIf(self, now: Callable[[TurnPhase], bool], command: Callable[[Session], Command]) -> None:
        """`_play`, in the phases `now` accepts only: at any other time the event
        is ignored, as the client's original move events always were."""
        self._play(lambda session: command(session) if now(session.phase) else None)


def _socketId() -> str:
    """The socket whose event is being handled (Flask-SocketIO sets it on the request;
    Flask's request type doesn't declare it)."""
    sid: str = cast(Any, request).sid
    return sid


def _toast(message: str) -> None:
    """A message for the sender, as a sentence."""
    emit("notify/toast", message[:1].upper() + message[1:])


def _officer(session: Session) -> Actor:
    """The officer whose turn it is."""
    actor = session.actor
    if actor is None:
        raise ValueError("no officer acts now")
    return Actor(actorType=actor)
