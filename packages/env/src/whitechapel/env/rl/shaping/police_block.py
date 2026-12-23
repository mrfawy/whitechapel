import math

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.shaping.jack_routes import JackRoutes
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side

SLACK_SCALE = 2.0  # track spaces: the slack a sigmoid step spans


class PoliceBlock(Shaper):
    """Police: has the whole formation cut Jack off from home? phi = sigmoid(-slack
    / SLACK_SCALE), the slack his moves left minus the fewest he needs to get home
    with every officer frozen where it stands (JackRoutes): ~1 cut off, ~0 easily
    home. Every officer counts through the crossings the formation holds, not
    only the nearest one (doc/stalled-learning.md, "formation potentials")."""

    side = Side.police
    name = "policeBlock"

    def __init__(self, weight: float):
        super().__init__(weight)
        self.routes = JackRoutes(loadBoard())

    def potential(self, game: Engine) -> float:
        facade = game.trackingFacade
        held = frozenset(o.id for o in facade.policeLocations())
        tokens = facade.tokens()
        needed = self.routes.fewestMovesHome(jackSpot(game), hideoutSpot(game), held, tokens)
        return _sigmoid(-(tokens.movesLeft - needed) / SLACK_SCALE)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, x))))
