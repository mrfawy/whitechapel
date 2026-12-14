"""A game's state as JSON, the `gameState` reply the web client draws from."""

from whitechapel.api.graph_json import getGraphAsJson
from whitechapel.api.route_graph import routeGraph
from whitechapel.env.engine import Engine
from whitechapel.play.officer_colors import OFFICER_COLORS


def getGameState(game: Engine, gameId: str) -> dict:
    """The game's state as the web client reads it. gameId: the game's name for
    the client (its room). Works with the belief off (no `navGraph`, no
    `candidate`) and before the first setup (nobody acts, nothing is placed)."""
    trackingFacade = game.trackingFacade
    belief = trackingFacade.belief.tracked
    actor = trackingFacade.activeActor()  # nobody before the first setup is entered
    return {
        "id": gameId,
        "state": type(game.fsm.currentState).__name__,
        "turn": actor.actorType if actor else None,
        "gameOver": game.end() is not None,
        "hideouts": [g.id for g in [trackingFacade.hideout()] if g is not None],
        "navGraph": getGraphAsJson(routeGraph(trackingFacade.belief)) if belief else None,
        "night": {
            "current": {
                "id": trackingFacade.night(),
                "killsLeft": 10,
                "jackMove": trackingFacade.pawnPosition(),
                "normalMovesLeft": trackingFacade.movesLeft(),
                "jackLoc": getattr(trackingFacade.jackLocation(), "id", None),  # None: reported Jack
                "policeColorMap": dict(OFFICER_COLORS),  # the web client draws the officers in these
                "police": [{"id": k, "node": v.id} for k, v in trackingFacade.policePositions().items()],
                "kills": [n.id for n in trackingFacade.murders()],
                "clues": [n.id for n in trackingFacade.publicRecord.cluesTonight],
            },
        },
        "highlightedCrossings": [c.id for c in trackingFacade.activeCrossings()],
        "highlightedSpots": [s.id for s in trackingFacade.activeSpots()],
        "highlightedEdges": [],  # kept until the web client is rebuilt on the play sessions (R12)
        "candidate": [{"node": spot.id, "score": s} for spot, s in trackingFacade.jackLocationBelief().items() if s > 0]
        if belief
        else [],
    }
