import numpy as np

from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import jackSpot
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side


class PoliceLocationBelief(Shaper):
    """Police: phi = log(location belief at Jack's true spot + eps): rewards
    evidence (clues, empty searches) that narrows the belief onto him."""

    side = Side.police
    name = "policeLocation"
    readsBelief = True

    def __init__(self, weight: float, eps: float):
        super().__init__(weight)
        self.eps = eps

    @classmethod
    def fromConfig(cls, config: RewardConfig) -> "Shaper":
        return cls(getattr(config, cls.name), config.eps)

    def potential(self, game: Engine) -> float:
        return float(np.log(game.trackingFacade.belief.locationBelief()[jackSpot(game)] + self.eps))
