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

Gunicorn runs `whitechapel.api.app:createApp()`; `python -m whitechapel.api.app`
runs the development server.
"""

from flask import Flask

from whitechapel.api.web_server import WebServer


def createApp() -> Flask:
    """The web server's app, with its own rooms (the socket handlers wrap it)."""
    return WebServer.create().app


if __name__ == "__main__":
    server = WebServer.create()
    server.socketio.run(server.app, allow_unsafe_werkzeug=True)
