import numpy as np

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side


class PoliceRouteDistance(Shaper):
    """Police: phi = -dist(nearest officer, Jack's shortest way home) / longest
    path, the way being every spot on a shortest path from Jack's true spot to
    his hideout. An officer on or beside his route can cut him off, as the
    cheater posts its officers along it; the police never see the route, so
    they collect this by standing across where the belief says it probably runs."""

    side = Side.police
    name = "policeRoute"

    def __init__(self, weight: float, graphFacade: GraphFacade):
        super().__init__(weight)
        board = loadBoard()
        self.crossingToSpot, self.spots = board.crossingDistances, board.spotDistances
        self.maxDist = float(board.longestPath)

    def potential(self, game: Engine) -> float:
        jack, home = jackSpot(game), hideoutSpot(game)
        way = np.flatnonzero(self.spots[jack] + self.spots[:, home] == self.spots[jack, home])
        officers = [game.trackingFacade.policeLocation(Actor(actorType=a)) for a in OFFICERS]
        nearest = min(float(self.crossingToSpot[o.idx, way].min()) for o in officers if o is not None)
        return -min(nearest / self.maxDist, 1.0)
