from logging import debug
from flask import Flask, jsonify, current_app
from flask_socketio import SocketIO, join_room, send, emit

import GraphLoader as gl
import GraphTraversal as gt
from Game import Game
from commands.JackCommands import MoveJackNormal
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.graph.JackGraph import JackLocation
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


@socketio.on("candidate")
def candidatePaths():
    global game
    result = {
        "candidate": {"pathCount": None},
        "critical": game.cache["critical"] if "critical" in game.cache else [],
    }

    response = result
    emit("candidate", result)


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


@socketio.on("start/move")
def startMove(moveId):
    global game
    if game.currentState.matches(GameStateType.START_MOVE_STATE):
        state: StartMoveState = game.currentState
        state.startMove(moveId)
        if state.isDone():
            game.changeState(state.getNextState())
            emit("state/changed", to=game.id)


@socketio.on("place/kill")
def placeKill(spotId):
    global game
    if game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK):
        state: CorpseOnSideWalkState = game.currentState
        state.placeKill(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit("state/changed", to=game.id)


@socketio.on("place/police")
def placePolice(spotId):
    global game

    if game.currentState.matches(GameStateType.ALARM_WHISTLES):
        state: AlarmWhistlesState = game.currentState
        p = state.placePolice(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit("state/changed", to=game.id)


@socketio.on("search/empty")
def searchEmpty(spotId):
    global game
    if game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
        state: CluesAndSuspicionState = game.currentState
        p = state.searchEmpty(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit("state/changed", to=game.id)


@socketio.on("search/clue")
def searchClue(spotId):
    global game
    if game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
        state: CluesAndSuspicionState = game.currentState
        p = state.searchClue(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit("state/changed", to=game.id)


@socketio.on("night/advance")
def advanceNight():
    global game
    if game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
        state: HuntingTheMonsterState = game.currentState
        state.advanceNight()
        if state.isDone():
            game.changeState(state.getNextState())
            emit("state/changed", to=game.id)


@socketio.on("next/normal")
def nextNormal():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextNormal()
        if state.isDone():
            game.changeState(state.getNextState())
            emit("state/changed", to=game.id)


@socketio.on("next/alley")
def nextAlley():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextAlley()
        if state.isDone():
            game.changeState(state.getNextState())
            emit("state/changed", to=game.id)


@socketio.on("next/coach")
def nextCoach():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextCoach()
        if state.isDone():
            game.changeState(state.getNextState())
            emit("state/changed", to=game.id)


@socketio.on("move/police/ai")
def movePoliceAI():
    global game

    if game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
        emit("notify/toast", "checking the most blah, please wait....", to=game.id)
        socketio.server.start_background_task(handlePoliceAI, game, socketio)


def handlePoliceAI(game, socketio):
    if game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
        state: HuntingTheMonsterState = game.currentState
        ai.movePoliceAI(state)
        if state.isDone():
            game.changeState(state.getNextState())
        socketio.emit("state/changed", to=game.id)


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


@socketio.on("future")
def futureCandidatePaths(k):
    global game
    response = game.futureCandidates(int(k))
    emit("future", response)


if __name__ == "__main__":
    socketio.run(app, allow_unsafe_werkzeug=True)
