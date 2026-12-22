from abc import ABC, abstractmethod

from whitechapel.env.engine import Engine
from whitechapel.env.rl.side import Side


class Shaper(ABC):
    """One shaping function (doc/rl-review.md R5): a potential phi(game) for one
    side, scaled by `weight`. The env turns potentials into rewards,
    F = gamma * phi(next decision) - phi(this decision), with phi = 0 at game
    end, so shaping speeds up learning without changing which strategy is best.

    A potential may read hidden information (Jack's true location): a reward is
    never an input to the policy. To try another shaping function, write a new
    Shaper and pass it to `Potentials`."""

    side: Side  # whose reward it shapes
    name: str  # its part of the side's potential in reports (TurnBasedEnv.potentialParts): its weight's name
    readsBelief: bool = False  # True: needs the police belief tracker running

    def __init__(self, weight: float):
        self.weight = weight

    def __call__(self, game: Engine) -> float:
        return self.weight * self.potential(game)

    @abstractmethod
    def potential(self, game: Engine) -> float:
        """The unweighted potential of this game state."""
