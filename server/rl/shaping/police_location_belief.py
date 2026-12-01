import numpy as np

from game import Game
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

    def potential(self, game: Game) -> float:
        tf = game.trackingFacade
        return float(np.log(tf.belief.locBeliefVector()[tf.getJackLoc().idx] + self.eps))
