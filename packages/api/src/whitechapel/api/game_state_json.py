"""A game's state as JSON, the `gameState` reply the web client draws from."""

from whitechapel.api.graph_json import getGraphAsJson
from whitechapel.env.fsm.game_status import GameStatus
from whitechapel.env.game import Game
from whitechapel.play.officer_colors import OFFICER_COLORS


def getGameState(game: Game, gameId: str) -> dict:
    """The game's state as the web client reads it. gameId: the game's name for
    the client (its room). Works with the belief off (no `navGraph`, no
    `candidate`) and before the first setup (nobody acts, nothing is placed)."""
    tf = game.trackingFacade
    belief = tf.belief.enabled
    actor = tf.getActiveActor()  # nobody before the first setup is entered
    return {
        "id": gameId,
        "state": type(game.fsm.currentState).__name__,
        "turn": actor.actorType if actor else None,
        "gameOver": game.getStatus() != GameStatus.IN_PROGRESS,
        "hideouts": [g.id for g in [tf.getJackGoal()] if g is not None],
        "navGraph": getGraphAsJson(tf.belief.navGraph()) if belief else None,
        "night": {
            "current": {
                "id": tf.getNight(),
                "killsLeft": 10,
                "jackMove": tf.getMove(),
                "normalMovesLeft": tf.movesLeft(),
                "jackLoc": getattr(tf.getJackLoc(), "id", None),  # None: reported Jack
                "policeColorMap": dict(OFFICER_COLORS),  # the web client draws the officers in these
                "police": [{"id": k, "node": v.id} for k, v in tf.policePositions().items()],
                "kills": [n.id for n in tf.priorKills()],
                "clues": [n.id for n in tf.publicRecord.cluesTonight],
            },
        },
        "highlightedCrossings": [c.id for c in tf.getActiveCrossings()],
        "highlightedSpots": [s.id for s in tf.getActiveSpots()],
        "highlightedEdges": [],  # kept until the web client is rebuilt on the play sessions (R12)
        "candidate": [{"node": spot.id, "score": s} for spot, s in tf.getJackLocBelief().items() if s > 0]
        if belief
        else [],
    }
