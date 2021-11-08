from flask import Flask, jsonify
import t

app = Flask(__name__)


@app.route("/")
def index():
    return jsonify({"name": "hello world!"})


@app.route("/board")
def board():
    g = t.loadGraph()
    response = jsonify(t.graphJson(g))
    response.headers.add('Access-Control-Allow-Origin', '*')
    return response


if __name__ == '__main__':
    app.run(host="0.0.0.0", debug=True)
