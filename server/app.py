import logging
from itertools import islice

import networkx as nx
from flask import Flask
from flask_socketio import SocketIO, emit, join_room
from networkx.algorithms.flow import shortest_augmenting_path

from commands.command import Command
from commands.jack_commands import MoveJackNormal
from commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.escape_the_night import EscapeTheNight
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.illegal_command import IllegalCommand
from game import Game
from web.game_state_json import getGameState
from web.graph_json import getGraphAsJson, getPathAsJson
from web.shortest_paths import allShortestPaths

log = logging.getLogger(__name__)

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", debug=True)


game: Game | None = None
gameId = ""  # the room playing it


@app.route("/")
def index():
    return "hello"


@socketio.on("connect")
def test_connect():
    log.info("client connected")


@socketio.on("disconnect")
def test_disconnect():
    log.info("client disconnected")


@socketio.on("newGame")
def newGame(roomId):
    global game, gameId
    game, gameId = Game(), roomId
    join_room(roomId)
    emit("state/changed", to=gameId)
    emit("notify/toast", "Starting new game!", to=gameId)


@socketio.on("gameState")
def state(roomId):
    # todo:fetch game from roomId
    global game
    emit("gameState", getGameState(game, gameId), to=gameId)


@socketio.on("board")
def board():
    global game
    if game:
        emit(
            "board",
            getGraphAsJson(game.graphFacade.boardGraph(), ignorePoints=False),
            to=gameId,
        )


@socketio.on("board/police")
def boardPolice():
    global game
    if game:
        emit(
            "board/police",
            getGraphAsJson(game.graphFacade.policeGraph()),
            to=gameId,
        )


@socketio.on("board/jack")
def boardJack():
    global game
    if game:
        emit("board/jack", getGraphAsJson(game.graphFacade.jackGraph()), to=gameId)


def play(cmd: Command):
    """Play a command built from the client's input. An illegal one is answered
    with a message; the game stays as it was."""
    try:
        game.fsm.processCmd(cmd, game.trackingFacade.getActiveActor())
    except IllegalCommand as e:
        emit("notify/toast", f"Not a legal move now{': ' + e.why if e.why else ''}")
        return
    emit("gameState", getGameState(game, gameId), to=gameId)


@socketio.on("move/jack")
def moveJack(spotId):
    if isinstance(game.fsm.currentState, EscapeTheNight):
        play(MoveJackNormal(to=game.graphFacade.spot(spotId)))


@socketio.on("move/police")
def movePolice(crossId):
    if isinstance(game.fsm.currentState, HuntingTheMonster):
        play(MovePolice(game.trackingFacade.getActiveActor(), to=game.graphFacade.crossing(crossId)))


@socketio.on("search")
def search(spotId):
    if isinstance(game.fsm.currentState, CluesAndSuspicion):
        play(PoliceSearch(game.trackingFacade.getActiveActor(), at=game.graphFacade.spot(spotId)))


@socketio.on("arrest")
def arrest(spotId):
    if isinstance(game.fsm.currentState, CluesAndSuspicion):
        play(PoliceArrest(game.trackingFacade.getActiveActor(), at=game.graphFacade.spot(spotId)))


@socketio.on("degree")
def degreeJack():
    sortedDegrees = sorted(game.graphFacade.jackGraph().degree(), key=lambda x: x[1], reverse=True)
    response = [{"node": n, "degree": d} for n, d in sortedDegrees]
    emit("degree", response)


@socketio.on("path/shortest")
def shortestPaths(source, target):
    global game
    paths = [
        getPathAsJson(p)
        for p in allShortestPaths(
            game.graphFacade.boardGraph(),
            game.graphFacade.jackGraph(),
            game.graphFacade.policeGraph(),
            source,
            target,
        )
    ]

    emit("path/shortest", paths)


@socketio.on("path/simple")
def simplePaths(source, target, cutoff):
    """The first `cutoff` shortest simple paths between two spots."""
    global game
    paths = [
        getPathAsJson(p)
        for p in islice(nx.shortest_simple_paths(game.graphFacade.jackGraph(), source, target), int(cutoff))
    ]
    emit("path/simple", paths)


@socketio.on("mincut")
def getMincut(source, target):
    global game
    res = {
        "source": source,
        "target": target,
        "nodes": list(
            nx.minimum_node_cut(game.graphFacade.jackGraph(), source, target, flow_func=shortest_augmenting_path)
        ),
    }

    emit("mincut", res)


@socketio.on("alley")
def alleySpots(spotId):
    global game
    response = {
        "source": [spotId],
        "alley": [s.id for s in game.graphFacade.getAlleyDestinations(game.graphFacade.spot(spotId))],
    }
    emit("alley", response)


if __name__ == "__main__":
    socketio.run(app, allow_unsafe_werkzeug=True)
