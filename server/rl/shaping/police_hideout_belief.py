import numpy as np

from rl.shaping.shaper import Shaper
from rl.side import Side


class PoliceHideoutBelief(Shaper):
    """Police: phi = log(hideout belief at Jack's true hideout + eps): rewards
    evidence that narrows the hideout belief."""

    side = Side.police
    readsBelief = True

    def __init__(self, weight: float, eps: float):
        super().__init__(weight)
        self.eps = eps

    def potential(self, game) -> float:
        tf = game.trackingFacade
        return float(np.log(tf.beliefTracker.hideoutBeliefVector()[tf.getJackGoal().idx] + self.eps))
