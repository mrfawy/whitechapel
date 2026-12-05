"""The game's state as the web client reads it (api/game_state_json.py)."""

import random

from whitechapel.api.game_state_json import getGameState
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.game import Game
from whitechapel.play.officer_colors import OFFICER_COLORS


def test_the_state_names_the_game_and_where_it_is():
    random.seed(3)
    game = Game()
    state = getGameState(game, "room-1")
    jack = game.trackingFacade.getJackLoc()
    assert jack is not None
    assert state["id"] == "room-1" and state["state"] == "EscapeTheNight" and state["turn"] == "jack"
    assert state["gameOver"] is False and state["hideouts"]
    night = state["night"]["current"]
    assert night["id"] == 0 and night["jackLoc"] == jack.id and night["kills"] == [jack.id]
    assert [p["id"] for p in night["police"]] == list(OFFICER_COLORS)
    assert night["policeColorMap"] == {
        "Police-1": "red",
        "Police-2": "blue",
        "Police-3": "yellow",
        "Police-4": "green",
        "Police-5": "maroon",
    }


def test_the_state_serialises_the_nav_graph():
    game = Game()
    state = getGameState(game, "room-1")
    ids = {n["id"] for n in state["navGraph"]["nodes"]}
    jack = game.trackingFacade.getJackLoc()
    assert jack is not None and jack.id in ids  # night start: the kill spot
    assert state["candidate"]


def test_the_state_works_without_the_belief_and_before_the_first_setup():
    state = getGameState(Game(belief=False), "room-1")
    assert state["navGraph"] is None and state["candidate"] == []
    waiting = getGameState(Game(options=GameOptions(setupEntered=True)), "room-1")  # nothing placed yet
    assert waiting["turn"] is None  # nobody acts yet
    assert waiting["highlightedSpots"] == [] and waiting["night"]["current"]["police"] == []
