"""The web server's socket API (app.py), the one the React client uses.

Needs the server dependency group: uv run --group server pytest tests/test_app.py
"""

import pytest

pytest.importorskip("flask_socketio")

import app as server  # noqa: E402


@pytest.fixture
def client():
    server.game = None
    c = server.socketio.test_client(server.app)
    c.emit("newGame", "room-1")
    c.get_received()
    yield c
    c.disconnect()


def reply(client, event, *args):
    """Emit `event` and return the payload of the reply with the same name."""
    client.emit(event, *args)
    replies = [r for r in client.get_received() if r["name"] == event]
    assert replies, f"no {event} reply"
    return replies[-1]["args"][0]


def test_a_new_game_announces_itself():
    server.game = None
    c = server.socketio.test_client(server.app)
    c.emit("newGame", "room-2")
    names = [r["name"] for r in c.get_received()]
    assert "state/changed" in names and "notify/toast" in names
    c.disconnect()


def test_the_game_state_reports_the_current_game(client):
    state = reply(client, "gameState", "room-1")
    assert state["gameOver"] is False
    night = state["night"]["current"]
    assert night["id"] == server.game.trackingFacade.getNight()
    assert len(night["police"]) == 5 and night["jackLoc"]
    assert state["candidate"]  # the police's location belief


def test_the_boards_are_served(client):
    for event in ("board", "board/police", "board/jack"):
        graph = reply(client, event)
        assert graph["nodes"] and graph["links"]


def test_the_human_player_tools_answer(client):
    gf = server.game.graphFacade
    spots = sorted(s.id for s in gf.getAllSpots())
    a, b = spots[0], spots[10]
    assert reply(client, "degree")
    assert reply(client, "path/shortest", a, b)
    assert reply(client, "path/simple", a, b, 4) is not None
    assert reply(client, "mincut", a, b)["nodes"] is not None
    assert reply(client, "alley", a)["source"] == [a]


def test_an_illegal_move_is_answered_and_changes_nothing(client):
    game = server.game
    gf, jack = game.graphFacade, game.trackingFacade.getJackLoc()
    away = next(s for s in gf.getAllSpots() if s != jack and s not in gf.getAdjSpots(jack))
    client.emit("move/jack", away.id)
    toasts = [r["args"][0] for r in client.get_received() if r["name"] == "notify/toast"]
    assert toasts and toasts[-1].startswith("Not a legal move now")
    assert game.trackingFacade.getJackLoc() == jack


def test_the_legacy_handlers_are_gone():
    handlers = set(server.socketio.server.handlers["/"])
    legacy = {
        "candidate",
        "start/move",
        "place/kill",
        "place/police",
        "next/normal",
        "next/alley",
        "next/coach",
        "move/police/ai",
        "future",
    }
    assert {"newGame", "gameState", "move/jack", "search"} <= handlers  # the live ones are registered
    assert not handlers & legacy
