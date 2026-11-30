import numpy as np

from rl.shaping.shaper import Shaper
from rl.side import Side


class PoliceLocationBelief(Shaper):
    """Police: phi = log(location belief at Jack's true spot + eps): rewards
    evidence (clues, empty searches) that narrows the belief onto him."""

    side = Side.police
    readsBelief = True

    def __init__(self, weight: float, eps: float):
        super().__init__(weight)
        self.eps = eps

    def potential(self, game) -> float:
        tf = game.trackingFacade
        return float(np.log(tf.beliefTracker.locBeliefVector()[tf.getJackLoc().idx] + self.eps))
