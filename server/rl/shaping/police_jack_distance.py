from commands.police_commands import PoliceActor
from components.track.belief.board_cache import crossingDistances, distances
from rl.encoding import OFFICERS
from rl.shaping.shaper import Shaper
from rl.side import Side


class PoliceJackDistance(Shaper):
    """Police: phi = -dist(nearest officer, Jack's true spot) / longest path.

    The police never see Jack, so the only way to collect this reward is to move
    towards where the belief says he probably is."""

    side = Side.police

    def __init__(self, weight: float, gf):
        super().__init__(weight)
        self.dist = crossingDistances(gf)
        spots = distances(gf)
        self.maxDist = float(spots[spots < 10_000].max())

    def potential(self, game) -> float:
        tf = game.trackingFacade
        jack = tf.getJackLoc().idx
        officers = [tf.getPoliceLocation(PoliceActor(actorType=a)) for a in OFFICERS]
        nearest = min(self.dist[o.idx, jack] for o in officers if o is not None)
        return -min(nearest / self.maxDist, 1.0)
