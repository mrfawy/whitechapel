from flask import Flask, jsonify
import GraphLoader as gl
from Game import Game
import t

app = Flask(__name__)


@app.route("/")
def index():
    return jsonify({"name": "hello world!"})


@app.route("/board")
def board():

    g = gl.loadGraph()
    game = Game("123", g)
    response = jsonify(game.getGraphAsJson(game.getBoardGraph()))
    response.headers.add('Access-Control-Allow-Origin', '*')
    return response


if __name__ == '__main__':
    app.run(host="0.0.0.0", debug=True)
