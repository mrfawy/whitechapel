from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import jackSpot
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side


class PoliceJackDistance(Shaper):
    """Police: phi = -dist(nearest officer, Jack's true spot) / longest path.

    The police never see Jack, so the only way to collect this reward is to move
    towards where the belief says he probably is."""

    side = Side.police
    name = "policeDistance"

    def __init__(self, weight: float, graphFacade: GraphFacade):
        super().__init__(weight)
        self.dist = loadBoard().crossingDistances
        self.maxDist = float(loadBoard().longestPath)

    def potential(self, game: Engine) -> float:
        jack = jackSpot(game)
        officers = [game.trackingFacade.policeLocation(Actor(actorType=a)) for a in OFFICERS]
        nearest = min(self.dist[o.idx, jack] for o in officers if o is not None)
        return -min(nearest / self.maxDist, 1.0)
