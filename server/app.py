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

# @app.route("/")
# def index():
#     return jsonify({"name": "Letters from white chapel server!"})


# @app.route("/reset")
# def reset():
#     global game
#     game = Game("123", gl.loadGraph())
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/state")
# def state():
#     global game
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/start/<moveId>")
# def startMove(moveId):
#     global game
#     game.startMove(moveId)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/police/place/<policeId>/<spotId>")
# def placePolice(policeId, spotId):
#     global game
#     game.placePolice(policeId, spotId)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/board")
# def board():
#     response = jsonify(gl.getGraphAsJson(
#         game.getBoardGraph(), ignorePoints=False))
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/board/police")
# def boardPolice():
#     g = gl.calcPoliceGraph(game.getBoardGraph())
#     response = jsonify(gl.getGraphAsJson(g))
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/board/jack")
# def boardJack():
#     g = gl.calcJackGraph(game.getBoardGraph())
#     response = jsonify(gl.getGraphAsJson(g))
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/kill/<spotId>", methods=['GET'])
# def addKill(spotId):
#     global game
#     game.addKill(spotId)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/search/empty/<spotId>", methods=['GET'])
# def searchEmpty(spotId):
#     global game
#     game.searchSpot(spotId)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/search/clue/<spotId>", methods=['GET'])
# def searchClue(spotId):
#     global game
#     game.searchSpot(spotId, hasClue=True)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/candidate")
# def candidatePaths():
#     global game
#     result = {
#         "candidate": {
#             "pathCount": None
#         },
#         "critical": game.cache['critical']if 'critical' in game.cache else []
#     }

#     response = jsonify(result)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/future/<k>")
# def futureCandidatePaths(k):
#     global game
#     response = jsonify(game.futureCandidates(int(k)))
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/alley/<spotId>")
# def findAlleyAdjacentSpots(spotId):
#     global game
#     result = {"source": [spotId],
#               "alley": gt.findAlleyAdjacentSpots(game.gJack, spotId)}
#     response = jsonify(result)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/next/normal")
# def nextNormal():
#     global game
#     game.moveStep()
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/next/alley")
# def nextAlley():
#     global game
#     game.moveStep(isAlley=True)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/next/coach")
# def nextCoach():
#     global game
#     game.moveStep(isCoach=True)
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/night/advance")
# def advanceNight():
#     global game
#     game.advanceNight()
#     response = jsonify(game.getGameSate())
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @app.route("/mincut/<source>/<target>")
# def getMincut(source, target):
#     global game
#     res = {"source": source,
#            "target": target,
#            "nodes": gt.minCuts(game.gJack, source, target)}
#     response = jsonify(res)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @ app.route("/shortest/<source>/<target>")
# def shortestPaths(source, target):
#     global game
#     paths = [gl.getPathAsJson(p) for p in gt.allShortestPaths(
#         game.g, game.gJack, game.gPolice, source, target)]
#     response = jsonify(paths)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @ app.route("/simple/<source>/<target>/<cutoff>")
# def simplePaths(source, target, cutoff):
#     global game
#     paths = [gl.getPathAsJson(p) for p in gt.allSimplePaths(
#         game.gJack, source, target, int(cutoff))]
#     response = jsonify(paths)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @ app.route("/degree")
# def degreeJack():
#     sortedDegrees = sorted(game.gJack.degree(),
#                            key=lambda x: x[1], reverse=True)
#     response = jsonify([{"node": n, "degree": d}
#                         for n, d in sortedDegrees])
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @ app.route("/alley/<spotId>")
# def alleyJack(spotId):
#     global game
#     response = jsonify(gt.findAlleyAdjacentSpots(game.g, spotId))
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


# @ app.route("/adjacent/spot/<crossId>")
# def getAdjacentSpotsFromCrossing(crossId):
#     global game
#     res = gt.getAdjacentSpotsFromCrossing(game.g, crossId)
#     response = jsonify(res)
#     response.headers.add('Access-Control-Allow-Origin', '*')
#     return response


@socketio.on('connect')
def test_connect():
    print("connected!!")
    emit('my_event', {'data': 'dummy values'})


@socketio.on('disconnect')
def test_disconnect():
    print('Client disconnected')


@socketio.on('newGame')
def handle_message():
    gameID = defaultRoom
    emit('my response', json)


if __name__ == '__main__':
    socketio.run(app)
