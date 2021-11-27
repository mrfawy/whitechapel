from logging import debug
from flask import Flask, jsonify, current_app
from flask_socketio import SocketIO, join_room, send, emit
from werkzeug.wrappers import response
import GraphLoader as gl
import GraphTraversal as gt
from Game import Game
from AlarmWhistlesState import AlarmWhistlesState
from EscapeInTheNightState import EscapeInTheNightState
from GameStateType import GameStateType
from StartMoveState import StartMoveState
from CorpseOnSideWalkState import CorpseOnSideWalkState
from HuntingTheMonsterState import HuntingTheMonsterState
from CluesAndSuspicionState import CluesAndSuspicionState
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", debug=True)


game: Game = None


@app.route("/")
def index():
    return "hello"


@socketio.on('connect')
def test_connect():
    print("connected!!")


@socketio.on('disconnect')
def test_disconnect():
    print('Client disconnected')


@socketio.on('newGame')
def newGame(roomId):
    global game
    game = Game(roomId, gl.loadGraph())
    game.changeState(StartMoveState(game))
    join_room(roomId)
    emit('state/changed')


@socketio.on("gameState")
def state(roomId):
    # todo:fetch game from roomId
    global game
    emit("gameState", game.getGameSate())


@socketio.on("candidate")
def candidatePaths():
    global game
    result = {
        "candidate": {
            "pathCount": None
        },
        "critical": game.cache['critical']if 'critical' in game.cache else []
    }

    response = result
    emit('candidate', result)


@socketio.on("board")
def board():
    response = gl.getGraphAsJson(
        game.getBoardGraph(), ignorePoints=False)
    emit("board", response)


@socketio.on("board/police")
def boardPolice():
    g = gl.calcPoliceGraph(game.getBoardGraph())
    response = gl.getGraphAsJson(g)
    emit("board/police", response)


@socketio.on("board/jack")
def boardJack():
    g = gl.calcJackGraph(game.getBoardGraph())
    response = gl.getGraphAsJson(g)
    emit("board/jack", response)


@socketio.on("degree")
def degreeJack():
    sortedDegrees = sorted(game.gJack.degree(),
                           key=lambda x: x[1], reverse=True)
    response = [{"node": n, "degree": d} for n, d in sortedDegrees]
    emit('degree', response)


@socketio.on("start/move")
def startMove(moveId):
    global game
    if game.currentState.matches(GameStateType.START_MOVE_STATE):
        state: StartMoveState = game.currentState
        state.startMove(moveId)
        if state.isDone():
            game.changeState(state.getNextState())
            emit('state/changed')


@socketio.on("place/kill")
def placeKill(spotId):
    global game
    if game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK):
        state: CorpseOnSideWalkState = game.currentState
        state.placeKill(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit('state/changed')


@socketio.on("place/police")
def placePolice(spotId):
    global game

    if game.currentState.matches(GameStateType.ALARM_WHISTLES):
        state: AlarmWhistlesState = game.currentState
        p = state.placePolice(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit('state/changed')


@socketio.on("search/empty")
def searchEmpty(spotId):
    global game
    if game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
        state: CluesAndSuspicionState = game.currentState
        p = state.searchEmpty(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit('state/changed')


@socketio.on("search/clue")
def searchClue(spotId):
    global game
    if game.currentState.matches(GameStateType.CLUES_AND_SUSPICION):
        state: CluesAndSuspicionState = game.currentState
        p = state.searchClue(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit('state/changed')


@socketio.on("night/advance")
def advanceNight():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.advanceNight()
        if state.isDone():
            game.changeState(state.getNextState())
            emit('state/changed')


@socketio.on("next/normal")
def nextNormal():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextNormal()
        if state.isDone():
            game.changeState(state.getNextState())
            emit('state/changed')


@socketio.on("next/alley")
def nextAlley():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextAlley()
        if state.isDone():
            game.changeState(state.getNextState())
            emit('state/changed')


@socketio.on("next/coach")
def nextCoach():
    global game
    if game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
        state: EscapeInTheNightState = game.currentState
        state.nextCoach()
        if state.isDone():
            game.changeState(state.getNextState())
            emit('state/changed')


@socketio.on("move/police")
def movePolice(spotId):
    global game

    if game.currentState.matches(GameStateType.HUNTING_THE_MONSTER):
        state: HuntingTheMonsterState = game.currentState
        p = state.movePolice(spotId)
        if state.isDone():
            game.changeState(state.getNextState())
        emit('state/changed')


@socketio.on("path/shortest")
def shortestPaths(source, target):
    global game
    paths = [gl.getPathAsJson(p) for p in gt.allShortestPaths(
        game.g, game.gJack, game.gPolice, source, target)]

    emit("path/shortest", paths)


@socketio.on("path/simple")
def simplePaths(source, target, cutoff):
    global game
    paths = [gl.getPathAsJson(p) for p in gt.allSimplePaths(
        game.gJack, source, target, int(cutoff))]
    emit("path/simple", paths)


@socketio.on("mincut")
def getMincut(source, target):
    global game
    res = {"source": source,
           "target": target,
           "nodes": gt.minCuts(game.gJack, source, target)}

    emit("mincut", res)


@socketio.on("alley")
def findAlleyAdjacentSpots(spotId):
    global game
    response = {"source": [spotId],
                "alley": gt.findAlleyAdjacentSpots(game.gJack, spotId)}
    emit("alley", response)


@socketio.on("future")
def futureCandidatePaths(k):
    global game
    response = game.futureCandidates(int(k))
    emit("future", response)


if __name__ == '__main__':
    socketio.run(app)
