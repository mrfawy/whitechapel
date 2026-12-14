"""The web server: the socket API the React client (packages/web) plays through.

One game per room (`api/rooms.py`), each a play session behind its room's lock.
A room nobody is in closes after a grace period (10 minutes), so a refresh or a
dropped connection finds its game again.
A socket plays in the room it last started a game in (`newGame`) or asked about
(`gameState`); the move events act on that room's game and answer with its new
state, sent to the whole room, or with a toast to the sender when the move is
illegal (the game stays as it was).

    newGame(roomId), gameState(roomId)   start / show a room's game
    play(command), commands()            any legal move (api/command_json.py), and the list of them
    move/jack, move/police,              the client's original moves: a normal move, an officer's
      search, arrest                       move (the officer whose turn it is), a search, an arrest
    board, board/police, board/jack,     the board and questions about it, answered to the sender
      degree, path/shortest, path/simple,  (they need no game)
      mincut, alley
"""

import logging
from collections.abc import Callable
from itertools import islice
from typing import Any, cast

import networkx as nx
from flask import Flask, request
from flask_socketio import SocketIO, emit, join_room, leave_room
from networkx.algorithms.flow import shortest_augmenting_path

from whitechapel.api.command_json import commandFromJson
from whitechapel.api.graph_json import getGraphAsJson, getPathAsJson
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

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

rooms = Rooms()
board = GraphFacade()  # the one board, the same in every game

JACK_TURN = {TurnPhase.jackMoves, TurnPhase.jackCoach, TurnPhase.jackDeclares}
CLUES = {TurnPhase.policeClues, TurnPhase.policeSearching}
NO_GAME = "No game here yet: start a new game"


def socketId() -> str:
    """The socket whose event is being handled (Flask-SocketIO sets it on the request;
    Flask's request type doesn't declare it)."""
    sid: str = cast(Any, request).sid
    return sid


def enter(roomId: str):
    """The socket plays in this room from now on (and hears its broadcasts, not another's)."""
    left = rooms.join(socketId(), roomId)
    if left is not None:
        leave_room(left)
    join_room(roomId)


def toast(message: str):
    """A message for the sender, as a sentence."""
    emit("notify/toast", message[:1].upper() + message[1:])


@app.route("/")
def index():
    return "hello"


@socketio.on("connect")
def connected():
    log.info("client connected")


@socketio.on("disconnect")
def disconnected():
    rooms.leave(socketId())
    log.info("client disconnected")


# ---------- games ----------


@socketio.on("newGame")
def newGame(roomId: str):
    rooms.newGame(roomId)
    enter(roomId)
    emit("state/changed", to=roomId)
    emit("notify/toast", "Starting new game!", to=roomId)


@socketio.on("gameState")
def gameState(roomId: str | None = None):
    """The game's state, to the whole room. A room id joins that room's game
    (none: the socket's own)."""
    room = rooms.find(roomId) if roomId is not None else rooms.of(socketId())
    if room is None:
        toast(NO_GAME)
        return
    enter(room.id)
    emit("gameState", room.state(), to=room.id)


@socketio.on("commands")
def commands():
    """The legal commands of whoever acts now, as `play` takes them (empty when the game is over)."""
    room = rooms.of(socketId())
    if room is None:
        toast(NO_GAME)
        return
    emit("commands", room.commands())


# ---------- moves ----------


def play(command: Callable[[Session], Command | None]):
    """Play the command `command` builds from the socket's game (None: not now,
    nothing is said). Played: the room gets the new state; refused: the sender
    gets a toast saying why."""
    room = rooms.of(socketId())
    if room is None:
        toast(NO_GAME)
        return
    try:
        refused = room.play(command)
    except ValueError as e:  # the client named no such command, spot or crossing
        refused = [f"not a legal move now: {e}"]
    if refused is None:
        return
    if refused:
        toast(refused[0])
        return
    emit("gameState", room.state(), to=room.id)


@socketio.on("play")
def playCommand(payload: object):
    """Any legal move, named as in api/command_json.py."""
    play(lambda session: commandFromJson(payload, board))


def playIn(phases: set[TurnPhase], command: Callable[[Session], Command]):
    """`play`, in these phases only: at any other time the event is ignored, as
    the client's original move events always were."""
    play(lambda session: command(session) if session.phase in phases else None)


@socketio.on("move/jack")
def moveJack(spotId: str):
    """Jack's normal move."""
    playIn(JACK_TURN, lambda session: MoveJackNormal(to=board.spot(spotId)))


@socketio.on("move/police")
def movePolice(crossId: str):
    """The move of the officer whose turn it is."""
    playIn({TurnPhase.policeMove}, lambda session: MovePolice(officer(session), to=board.crossing(crossId)))


@socketio.on("search")
def search(spotId: str):
    """A search by the officer whose turn it is."""
    playIn(CLUES, lambda session: PoliceSearch(officer(session), at=board.spot(spotId)))


@socketio.on("arrest")
def arrest(spotId: str):
    """An arrest by the officer whose turn it is."""
    playIn(CLUES, lambda session: PoliceArrest(officer(session), at=board.spot(spotId)))


def officer(session: Session) -> Actor:
    """The officer whose turn it is."""
    actor = session.actor
    if actor is None:
        raise ValueError("no officer acts now")
    return Actor(actorType=actor)


# ---------- the board ----------


@socketio.on("board")
def boardGraph():
    emit("board", getGraphAsJson(board.boardGraph(), ignorePoints=False))


@socketio.on("board/police")
def policeGraph():
    emit("board/police", getGraphAsJson(board.policeGraph()))


@socketio.on("board/jack")
def jackGraph():
    emit("board/jack", getGraphAsJson(board.jackGraph()))


@socketio.on("degree")
def degreeJack():
    sortedDegrees = sorted(board.jackGraph().degree(), key=lambda x: x[1], reverse=True)
    emit("degree", [{"node": n, "degree": d} for n, d in sortedDegrees])


@socketio.on("path/shortest")
def shortestPaths(source: str, target: str):
    paths = allShortestPaths(board.boardGraph(), board.jackGraph(), board.policeGraph(), source, target)
    emit("path/shortest", [getPathAsJson(p) for p in paths])


@socketio.on("path/simple")
def simplePaths(source: str, target: str, cutoff):
    """The first `cutoff` shortest simple paths between two spots."""
    paths = islice(nx.shortest_simple_paths(board.jackGraph(), source, target), int(cutoff))
    emit("path/simple", [getPathAsJson(p) for p in paths])


@socketio.on("mincut")
def minimumCut(source: str, target: str):
    cut = nx.minimum_node_cut(board.jackGraph(), source, target, flow_func=shortest_augmenting_path)
    emit("mincut", {"source": source, "target": target, "nodes": list(cut)})


@socketio.on("alley")
def alleySpots(spotId: str):
    alley = [s.id for s in board.getAlleyDestinations(board.spot(spotId))]
    emit("alley", {"source": [spotId], "alley": alley})


if __name__ == "__main__":
    socketio.run(app, allow_unsafe_werkzeug=True)
