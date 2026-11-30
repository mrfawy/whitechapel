from components.track.belief.board_cache import distances
from rl.shaping.shaper import Shaper
from rl.side import Side


class JackHideoutDistance(Shaper):
    """Jack: phi = -dist(Jack, hideout) / longest path, so every step towards
    home is rewarded at once."""

    side = Side.jack

    def __init__(self, weight: float, gf):
        super().__init__(weight)
        self.dist = distances(gf)
        self.maxDist = float(self.dist[self.dist < 10_000].max())

    def potential(self, game) -> float:
        tf = game.trackingFacade
        return -min(self.dist[tf.getJackLoc().idx, tf.getJackGoal().idx] / self.maxDist, 1.0)
