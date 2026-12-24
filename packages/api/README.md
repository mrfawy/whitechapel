# whitechapel-api

The game server for the web client: Flask-SocketIO rooms, each a play session (`make run-server`, port 5000).

- `app.py`: the socket events (a contract with the client: names and payloads change only together with it); `rooms.py`, `room.py`: one game per room.
- `game_state_json.py`, `command_json.py`, `graph_json.py`: the JSON the client reads.

How it fits with the other packages: [architecture](../../doc/architecture.md).
