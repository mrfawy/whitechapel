from abc import ABC, abstractmethod

from whitechapel.env.engine import Engine
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side


class Shaper(ABC):
    """One shaping function (doc/rl-review.md R5): a potential phi(game) for one
    side, scaled by `weight`. The env turns potentials into rewards,
    F = phi(next decision) - phi(this decision), and over every night the
    shaping adds up to zero (core/turn_based_env.py), so it speeds up learning
    without changing which strategy is best or what a game totals.

    A potential may read hidden information (Jack's true location): a reward is
    never an input to the policy. To add a shaping function: a Shaper subclass
    naming its weight (`name`, a field of RewardConfig, 0 by default to leave it
    out), listed in potentials.py's SHAPERS."""

    side: Side  # whose reward it shapes
    name: str  # its weight's field in RewardConfig
    readsBelief: bool = False  # True: needs the police belief tracker running

    def __init__(self, weight: float):
        self.weight = weight

    @classmethod
    def fromConfig(cls, config: RewardConfig) -> "Shaper":
        """This shaper, weighted by its field of `config` (`name`)."""
        return cls(getattr(config, cls.name))

    def __call__(self, game: Engine) -> float:
        return self.weight * self.potential(game)

    @abstractmethod
    def potential(self, game: Engine) -> float:
        """The unweighted potential of this game state."""
