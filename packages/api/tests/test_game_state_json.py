"""The game's state as the web client reads it (api/game_state_json.py)."""

from whitechapel.api.game_state_json import gameStateJson
from whitechapel.core.testing.present import present
from whitechapel.play import Seating, Session
from whitechapel.play.officer_colors import OFFICER_COLORS


def test_the_state_names_the_game_and_where_it_is():
    session = Session(Seating.hotseat(), seed=3)
    state = gameStateJson(session, "room-1")
    jack = present(session.facts.jackSpot)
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
    session = Session(Seating.hotseat())
    state = gameStateJson(session, "room-1")
    ids = {n["id"] for n in state["navGraph"]["nodes"]}
    assert present(session.facts.jackSpot).id in ids  # night start: the kill spot
    assert state["candidate"]


def test_the_state_works_before_the_first_setup():
    waiting = gameStateJson(Session(Seating.assistPolice()), "room-1")  # nothing placed yet
    assert waiting["turn"] is None  # nobody acts yet
    assert waiting["highlightedSpots"] == [] and waiting["night"]["current"]["police"] == []
