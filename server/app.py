from flask import Flask
from flask_socketio import SocketIO, join_room, emit

import GraphLoader as gl
import GraphTraversal as gt
from Game import Game
from commands.JackCommands import MoveJackNormal
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from fsm.CluesAndSuspicion import CluesAndSuspicion
from fsm.EscapeTheNight import EscapeTheNight
from fsm.HuntingTheMonster import HuntingTheMonster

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
            gl.getGraphAsJson(game.graphFacade.gBoard.gBoard, ignorePoints=False),
            to=game.id,
        )


@socketio.on("board/police")
def boardPolice():
    global game
    if game:
        emit(
            "board/police",
            gl.getGraphAsJson(game.graphFacade.gPolice.gPolice),
            to=game.id,
        )


@socketio.on("board/jack")
def boardJack():
    global game
    if game:
        emit("board/jack", gl.getGraphAsJson(game.graphFacade.gJack.gJack), to=game.id)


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
                PoliceActor(actorType=game.trackingFacade.getActiveActor().actorType),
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
                PoliceActor(actorType=game.trackingFacade.getActiveActor().actorType),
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
                PoliceActor(actorType=game.trackingFacade.getActiveActor().actorType),
                at=game.graphFacade.gJack.populateJackLoc(spotId),
            ),
            game.trackingFacade.getActiveActor(),
        )

        emit("gameState", game.getGameSate(), to=game.id)


@socketio.on("degree")
def degreeJack():
    sortedDegrees = sorted(
        game.graphFacade.gJack.gJack.degree(), key=lambda x: x[1], reverse=True
    )
    response = [{"node": n, "degree": d} for n, d in sortedDegrees]
    emit("degree", response)


@socketio.on("path/shortest")
def shortestPaths(source, target):
    global game
    paths = [
        gl.getPathAsJson(p)
        for p in gt.allShortestPaths(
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
    global game
    paths = [
        gl.getPathAsJson(p)
        for p in gt.allSimplePaths(
            game.graphFacade.gJack.gJack, source, target, int(cutoff)
        )
    ]
    emit("path/simple", paths)


@socketio.on("mincut")
def getMincut(source, target):
    global game
    res = {
        "source": source,
        "target": target,
        "nodes": gt.minCuts(game.graphFacade.gJack.gJack, source, target),
    }

    emit("mincut", res)


@socketio.on("alley")
def findAlleyAdjacentSpots(spotId):
    global game
    response = {
        "source": [spotId],
        "alley": gt.findAlleyAdjacentSpots(game.graphFacade.gJack.gJack, spotId),
    }
    emit("alley", response)


if __name__ == "__main__":
    socketio.run(app, allow_unsafe_werkzeug=True)
