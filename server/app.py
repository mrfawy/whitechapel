from itertools import islice

import networkx as nx
from flask import Flask
from flask_socketio import SocketIO, emit, join_room
from networkx.algorithms.flow import shortest_augmenting_path

from commands.jack_commands import MoveJackNormal
from commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from components.graph.board_topology import findAlleyAdjacentSpots
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.escape_the_night import EscapeTheNight
from fsm.hunting_the_monster import HuntingTheMonster
from game import Game
from web.graph_json import getGraphAsJson, getPathAsJson
from web.shortest_paths import allShortestPaths

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", debug=True)


game: Game = None


@app.route("/")
def index():
    return "hello"


@socketio.on("connect")
def test_connect():
    print("connected!!")


@socketio.on("disconnect")
def test_disconnect():
    print("Client disconnected")


@socketio.on("newGame")
def newGame(roomId):
    global game
    game = Game(roomId)
    join_room(roomId)
    emit("state/changed", to=game.id)
    emit("notify/toast", "Starting new game!", to=game.id)


@socketio.on("gameState")
def state(roomId):
    # todo:fetch game from roomId
    global game
    emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("board")
def board():
    global game
    if game:
        emit(
            "board",
            getGraphAsJson(game.graphFacade.gBoard.gBoard, ignorePoints=False),
            to=game.id,
        )


@socketio.on("board/police")
def boardPolice():
    global game
    if game:
        emit(
            "board/police",
            getGraphAsJson(game.graphFacade.gPolice.gPolice),
            to=game.id,
        )


@socketio.on("board/jack")
def boardJack():
    global game
    if game:
        emit("board/jack", getGraphAsJson(game.graphFacade.gJack.gJack), to=game.id)


@socketio.on("move/jack")
def moveJack(spotId):
    global game

    if isinstance(game.fsm.currentState, EscapeTheNight):
        game.fsm.processCmd(
            MoveJackNormal(to=game.graphFacade.gJack.populateJackLoc(spotId)),
            game.trackingFacade.getActiveActor(),
        )

        emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("move/police")
def movePolice(crossId):
    global game

    if isinstance(game.fsm.currentState, HuntingTheMonster):
        game.fsm.processCmd(
            MovePolice(
                game.trackingFacade.getActiveActor(),
                to=game.graphFacade.gPolice.populatePoliceLoc(crossId),
            ),
            game.trackingFacade.getActiveActor(),
        )

        emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("search")
def search(spotId):
    global game

    if isinstance(game.fsm.currentState, CluesAndSuspicion):
        game.fsm.processCmd(
            PoliceSearch(
                game.trackingFacade.getActiveActor(),
                at=game.graphFacade.gJack.populateJackLoc(spotId),
            ),
            game.trackingFacade.getActiveActor(),
        )

        emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("arrest")
def arrest(spotId):
    global game

    if isinstance(game.fsm.currentState, CluesAndSuspicion):
        game.fsm.processCmd(
            PoliceArrest(
                game.trackingFacade.getActiveActor(),
                at=game.graphFacade.gJack.populateJackLoc(spotId),
            ),
            game.trackingFacade.getActiveActor(),
        )

        emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("degree")
def degreeJack():
    sortedDegrees = sorted(game.graphFacade.gJack.gJack.degree(), key=lambda x: x[1], reverse=True)
    response = [{"node": n, "degree": d} for n, d in sortedDegrees]
    emit("degree", response)


@socketio.on("path/shortest")
def shortestPaths(source, target):
    global game
    paths = [
        getPathAsJson(p)
        for p in allShortestPaths(
            game.graphFacade.gBoard.gBoard,
            game.graphFacade.gJack.gJack,
            game.graphFacade.gPolice.gPolice,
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
        for p in islice(nx.shortest_simple_paths(game.graphFacade.gJack.gJack, source, target), int(cutoff))
    ]
    emit("path/simple", paths)


@socketio.on("mincut")
def getMincut(source, target):
    global game
    res = {
        "source": source,
        "target": target,
        "nodes": list(
            nx.minimum_node_cut(game.graphFacade.gJack.gJack, source, target, flow_func=shortest_augmenting_path)
        ),
    }

    emit("mincut", res)


@socketio.on("alley")
def alleySpots(spotId):
    global game
    response = {
        "source": [spotId],
        "alley": findAlleyAdjacentSpots(game.graphFacade.gJack.gJack, spotId),
    }
    emit("alley", response)


if __name__ == "__main__":
    socketio.run(app, allow_unsafe_werkzeug=True)
