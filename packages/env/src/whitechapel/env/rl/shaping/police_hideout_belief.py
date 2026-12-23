import numpy as np

from whitechapel.env.engine import Engine
from whitechapel.env.rl.game_facts import hideoutSpot
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.side import Side


class PoliceHideoutBelief(Shaper):
    """Police: phi = log(hideout belief at Jack's true hideout + eps): rewards
    evidence that narrows the hideout belief."""

    side = Side.police
    name = "policeHideout"
    readsBelief = True

    def __init__(self, weight: float, eps: float):
        super().__init__(weight)
        self.eps = eps

    @classmethod
    def fromConfig(cls, config: RewardConfig) -> "Shaper":
        return cls(getattr(config, cls.name), config.eps)

    def potential(self, game: Engine) -> float:
        return float(np.log(game.trackingFacade.belief.hideoutBelief()[hideoutSpot(game)] + self.eps))
