"""The React client's own events (packages/web/src): they still answer, in their old shapes."""

from packages.api.tests.web_moves import board, first, jackLoc, named, playUntil
from whitechapel.env.testing.spots import neighbouringSpots

STATE_KEYS = {
    "id",
    "state",
    "turn",
    "gameOver",
    "hideouts",
    "navGraph",
    "night",
    "highlightedCrossings",
    "highlightedSpots",
    "highlightedEdges",
    "candidate",
}
NIGHT_KEYS = {"id", "killsLeft", "jackMove", "normalMovesLeft", "jackLoc", "policeColorMap", "police", "kills", "clues"}


def gameStates(received) -> list[dict]:
    return [r["args"][0] for r in received if r["name"] == "gameState"]


def test_a_new_game_announces_itself(connect):
    player = connect()
    names = [r["name"] for r in player.send("newGame", "room-1")]
    assert names == ["state/changed", "notify/toast"]


def test_the_game_state_has_its_old_shape(player):
    state = player.reply("gameState", "room-1")
    assert set(state) == STATE_KEYS and set(state["night"]["current"]) == NIGHT_KEYS
    assert state["id"] == "room-1" and state["gameOver"] is False
    night = state["night"]["current"]
    assert night["id"] == 0 and len(night["police"]) == 5 and night["jackLoc"]
    assert state["candidate"]  # the police's location belief


def test_the_original_moves_play_a_round(player):
    state = player.state()
    move = first(player.commands(), "MoveJackNormal")
    state = gameStates(player.send("move/jack", move["to"]))[-1]
    assert jackLoc(state) == move["to"] and state["turn"] == "Police-1"
    for officer in state["night"]["current"]["police"]:  # every officer stays where he is
        assert state["turn"] == officer["id"]
        state = gameStates(player.send("move/police", officer["node"]))[-1]
    assert state["state"] == "CluesAndSuspicion"
    officer = state["turn"]
    target = first(player.commands(), "PoliceSearch")["at"]
    state = gameStates(player.send("search", target))[-1]
    assert state["turn"] != officer or target not in state["highlightedSpots"]  # searched: done, or searching on
    _, commands = playUntil(player, lambda state, commands: bool(named(commands, "PoliceArrest")))
    arrest = first(commands, "PoliceArrest")
    assert gameStates(player.send("arrest", arrest["at"]))


def test_an_illegal_move_is_answered_and_changes_nothing(player):
    state = player.state()
    jack = board.spot(jackLoc(state))
    away = next(s for s in board.spots() if s != jack and s not in neighbouringSpots(jack))
    toasts = player.toasts("move/jack", away.id)
    assert toasts and toasts[-1].startswith("Not a legal move now")
    assert toasts == ["Not a legal move now: Jack moves to spot " + str(away.label)]
    assert player.toasts("move/jack", "nowhere") == ["Not a legal move now: invalid id:nowhere"]
    assert player.state() == state


def test_a_move_out_of_its_phase_is_ignored(player):
    state = player.state()  # Jack's turn
    crossing = state["night"]["current"]["police"][0]["node"]
    for event, target in (("move/police", crossing), ("search", jackLoc(state)), ("arrest", jackLoc(state))):
        assert player.send(event, target) == []
    assert player.state() == state


def test_the_boards_are_served(player):
    for event in ("board", "board/police", "board/jack"):
        graph = player.reply(event)
        assert graph["nodes"] and graph["links"]


def test_the_board_tools_answer_without_a_game(connect):
    player = connect()  # no game: the board is the same in every game
    spots = sorted(s.id for s in board.spots())
    a, b = spots[0], spots[10]
    assert player.reply("board")["nodes"]
    assert player.reply("degree")
    assert player.reply("path/shortest", a, b)
    assert player.reply("path/simple", a, b, 4) is not None
    assert player.reply("mincut", a, b)["nodes"] is not None
    assert player.reply("alley", a)["source"] == [a]


def test_the_legacy_handlers_are_gone(server):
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
    assert {"newGame", "gameState", "move/jack", "search", "play", "commands"} <= handlers
    assert not handlers & legacy
