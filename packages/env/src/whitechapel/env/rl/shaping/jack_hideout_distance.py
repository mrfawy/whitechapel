from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side


class JackHideoutDistance(Shaper):
    """Jack: phi = -dist(Jack, hideout) / longest path, so every step towards
    home is rewarded at once."""

    side = Side.jack
    name = "jackDistance"

    def __init__(self, weight: float, graphFacade: GraphFacade):
        super().__init__(weight)
        self.dist = loadBoard().spotDistances
        self.maxDist = float(loadBoard().longestPath)

    def potential(self, game: Engine) -> float:
        return -min(self.dist[jackSpot(game), hideoutSpot(game)] / self.maxDist, 1.0)
