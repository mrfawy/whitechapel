from logging import debug
from flask import Flask, jsonify, current_app
from flask_socketio import SocketIO, send, emit
from werkzeug.wrappers import response
import GraphLoader as gl
import GraphTraversal as gt
from Game import Game


app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", debug=True)


defaultRoom = "123"


game = Game(defaultRoom, gl.loadGraph())


@app.route("/")
def index():
    return "hello"

# @app.route("/state")
# def state():
#     global game
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


@socketio.on('connect')
def test_connect():
    print("connected!!")


@socketio.on('disconnect')
def test_disconnect():
    print('Client disconnected')


@socketio.on('newGame')
def handle_message():
    gameID = defaultRoom
    emit('my response', json)


@socketio.on('reset')
def reset():
    global game
    game = Game("123", gl.loadGraph())
    response = game.getGameSate()
    emit('reset', response)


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
    game.startMove(moveId)
    emit("gameState", game.getGameSate())
    emit("start/move")


@socketio.on("kill")
def addKill(spotId):
    global game
    game.addKill(spotId)
    emit("gameState", game.getGameSate())


@socketio.on("place/police")
def placePolice(policeId, spotId):
    global game
    game.placePolice(policeId, spotId)
    emit("gameState", game.getGameSate())


@socketio.on("adjacent/spot")
def getAdjacentSpotsFromCrossing(crossId):
    global game
    res = gt.getAdjacentSpotsFromCrossing(game.g, crossId)
    emit('adjacent/spot', res)


@socketio.on("search/empty")
def searchEmpty(spotId):
    global game
    game.searchSpot(spotId)
    response = jsonify(game.getGameSate())
    emit("gameState", game.getGameSate())


@socketio.on("search/clue")
def searchClue(spotId):
    global game
    game.searchSpot(spotId, hasClue=True)
    emit("gameState", game.getGameSate())


@socketio.on("night/advance")
def advanceNight():
    global game
    game.advanceNight()
    emit("gameState", game.getGameSate())
    emit("night/advance")


@socketio.on("next/normal")
def nextNormal():
    global game
    game.moveStep()
    emit("gameState", game.getGameSate())
    emit("next/normal")


@socketio.on("next/alley")
def nextAlley():
    global game
    game.moveStep(isAlley=True)
    emit("gameState", game.getGameSate())
    emit("next/alley")


@socketio.on("next/coach")
def nextCoach():
    global game
    game.moveStep(isCoach=True)
    emit("gameState", game.getGameSate())
    emit("next/coach")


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
