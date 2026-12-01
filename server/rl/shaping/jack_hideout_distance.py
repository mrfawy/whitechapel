from components.graph.graph_facade import GraphFacade
from game import Game
from rl.game_facts import hideoutSpot, jackSpot
from rl.shaping.shaper import Shaper
from rl.side import Side


class JackHideoutDistance(Shaper):
    """Jack: phi = -dist(Jack, hideout) / longest path, so every step towards
    home is rewarded at once."""

    side = Side.jack

    def __init__(self, weight: float, gf: GraphFacade):
        super().__init__(weight)
        self.dist = gf.board.spotDistances
        self.maxDist = float(gf.board.longestPath)

    def potential(self, game: Game) -> float:
        return -min(self.dist[jackSpot(game), hideoutSpot(game)] / self.maxDist, 1.0)
