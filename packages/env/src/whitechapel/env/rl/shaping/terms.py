"""The terms the shapers' formulas are made of (env/rl/shaping/): each a fact of
the true game state, unscaled. A potential may read hidden information (Jack's
true spot and hideout): a reward is never an input to the policy, and the
police collect it by acting where their belief says Jack probably is.

The distances are normalised by the board's longest path and capped at 1; the
formation terms (`blocked`, `arrestCoverage`) are between 0 and 1, ~1 when the
police have Jack cut off or covered."""

import math

import numpy as np

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.shaping.jack_routes import JackRoutes

BELIEF_EPS = 1e-3  # added to a belief before its log: where the belief is 0, the log stays finite
SLACK_SCALE = 2.0  # track spaces: the slack a sigmoid step spans, in the formation terms
OFFICER_MOVE = 2  # crossings an officer moves a turn (rulebook p. 16)
SIGMOID_CAP = 50.0  # math.exp's argument kept within +-this: beyond it the sigmoid is 0 or 1 anyway


def jackDistanceHome(game: Engine) -> float:
    """Jack's distance to his hideout."""
    board = loadBoard()
    return min(board.spotDistances[jackSpot(game), hideoutSpot(game)] / float(board.longestPath), 1.0)


def officerDistanceToJack(game: Engine) -> float:
    """The nearest officer's distance to Jack's true spot."""
    board = loadBoard()
    jack = jackSpot(game)
    nearest = min(board.crossingDistances[o.idx, jack] for o in _officers(game))
    return min(nearest / float(board.longestPath), 1.0)


def officerDistanceToRoute(game: Engine) -> float:
    """The nearest officer's distance to Jack's shortest way home: every spot on a
    shortest path from his true spot to his hideout. An officer on or beside his
    route can cut him off, as the cheater posts its officers along it."""
    board = loadBoard()
    spots, jack, home = board.spotDistances, jackSpot(game), hideoutSpot(game)
    way = np.flatnonzero(spots[jack] + spots[:, home] == spots[jack, home])
    nearest = min(float(board.crossingDistances[o.idx, way].min()) for o in _officers(game))
    return min(nearest / float(board.longestPath), 1.0)


def beliefAtJack(game: Engine) -> float:
    """log(the police's location belief at Jack's true spot + BELIEF_EPS): it grows
    with evidence (clues, empty searches) that narrows the belief onto him. 0 on
    a game that tracks no belief."""
    belief = game.trackingFacade.belief
    if not belief.tracked:
        return 0.0
    return float(np.log(belief.locationBelief()[jackSpot(game)] + BELIEF_EPS))


def beliefAtHideout(game: Engine) -> float:
    """log(the police's hideout belief at Jack's true hideout + BELIEF_EPS): it
    grows with evidence that narrows the hideout belief. 0 on a game that tracks
    no belief."""
    belief = game.trackingFacade.belief
    if not belief.tracked:
        return 0.0
    return float(np.log(belief.hideoutBelief()[hideoutSpot(game)] + BELIEF_EPS))


def blocked(game: Engine) -> float:
    """P_block: has the whole formation cut Jack off from home? sigmoid(-slack /
    SLACK_SCALE), the slack his moves left minus the fewest he needs to get home
    with every officer frozen where it stands (JackRoutes): ~1 cut off, ~0
    easily home. Every officer counts through the crossings the formation
    holds, not only the nearest one (doc/stalled-learning.md, "formation
    potentials")."""
    facade = game.trackingFacade
    held = frozenset(o.id for o in facade.policeLocations())
    tokens = facade.tokens()
    needed = JackRoutes(loadBoard()).fewestMovesHome(jackSpot(game), hideoutSpot(game), held, tokens)
    return _sigmoid(-(tokens.movesLeft - needed) / SLACK_SCALE)


def arrestCoverage(game: Engine) -> float:
    """P_arrest: the share of the spots Jack can move to next (normal moves past no
    officer, and an alley or a coach while he has their tokens) that some officer
    can reach, with one move, a crossing next to, from where it could arrest him
    there (rulebook p. 16): 1 wherever he steps, an officer can be there."""
    board, facade = loadBoard(), game.trackingFacade
    officers = facade.policeLocations()
    held = frozenset(o.id for o in officers)
    ahead = JackRoutes(board).nextSpots(jackSpot(game), held, facade.tokens())
    if not ahead:
        return 1.0
    covered = [s for s in ahead if any(board.crossingDistances[o.idx, s] <= OFFICER_MOVE for o in officers)]
    return len(covered) / len(ahead)


def _officers(game: Engine) -> list[PoliceLocation]:
    """Where the officers on the board stand."""
    located = [game.trackingFacade.policeLocation(Actor(actorType=a)) for a in OFFICERS]
    return [o for o in located if o is not None]


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-SIGMOID_CAP, min(SIGMOID_CAP, x))))
