"""A game's state as JSON, the `gameState` reply the web client draws from."""

from whitechapel.api.graph_json import graphJson
from whitechapel.api.route_graph import routeGraph
from whitechapel.play.game_facts import GameFacts
from whitechapel.play.officer_colors import OFFICER_COLORS
from whitechapel.play.session import Session

KILLS_LEFT = 10  # the web client shows it; part of the socket contract, not a fact of the game
NO_EDGES: list[str] = []  # `highlightedEdges`: the client reads it, nothing highlights edges


def gameStateJson(session: Session, roomId: str) -> dict:
    """The game's state as the web client reads it. roomId: the game's name for
    the client. Works before the first setup too (nobody acts, nothing is placed)."""
    facts = session.facts
    return {
        "id": roomId,
        "state": facts.stateName,
        "turn": facts.actor,
        "gameOver": session.over,
        "hideouts": [hideout.id for hideout in [facts.hideout] if hideout is not None],
        "navGraph": graphJson(routeGraph(facts.belief)),
        "night": {"current": _nightJson(facts)},
        "highlightedCrossings": [crossing.id for crossing in facts.activeCrossings],
        "highlightedSpots": [spot.id for spot in facts.activeSpots],
        "highlightedEdges": NO_EDGES,
        "candidate": _candidatesJson(facts),
    }


def _nightJson(facts: GameFacts) -> dict:
    """Tonight: the move track, Jack (None: a reported Jack), the officers, the murders and the clues."""
    return {
        "id": facts.night,
        "killsLeft": KILLS_LEFT,
        "jackMove": facts.moveTrack,
        "normalMovesLeft": facts.movesLeft,
        "jackLoc": facts.jackSpot.id if facts.jackSpot is not None else None,
        "policeColorMap": dict(OFFICER_COLORS),  # the web client draws the officers in these
        "police": [{"id": officer, "node": crossing.id} for officer, crossing in facts.policePositions.items()],
        "kills": [murder.id for murder in facts.murders],
        "clues": [clue.id for clue in facts.publicRecord.cluesTonight],
    }


def _candidatesJson(facts: GameFacts) -> list[dict]:
    """The spots the police belief holds Jack may be on, with their shares."""
    return [{"node": spot.id, "score": share} for spot, share in facts.locationBelief.items() if share > 0]
