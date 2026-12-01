"""Pluggable rewards (doc/rl-review.md R5, B2).
outcome:  zero-sum, +1 for the winner and -1 for the loser, at game end (the env).
shaping:  potential-based, F = gamma * phi(next decision) - phi(this decision),
          which speeds up learning without changing which strategy is best.
          phi is 0 at game end. Each shaping function is a `Shaper`
          (rl/shaping/); a side's phi is the sum of its shapers.
"""

from collections.abc import Iterable

from rl.reward_config import RewardConfig
from rl.shaping import JackHideoutDistance, PoliceHideoutBelief, PoliceJackDistance, PoliceLocationBelief, Shaper
from rl.side import Side


class Potentials:
    """The shapers of both sides; `potentials(side, game)` is that side's phi."""

    def __init__(self, shapers: Iterable[Shaper]):
        self.shapers: list[Shaper] = [s for s in shapers if s.weight]

    @classmethod
    def fromConfig(cls, config: RewardConfig, gf) -> "Potentials":
        """The default shapers, weighted by the config (a weight of 0 leaves one out)."""
        return cls(
            [
                JackHideoutDistance(config.jack_distance, gf),
                PoliceJackDistance(config.police_distance, gf),
                PoliceLocationBelief(config.police_location, config.eps),
                PoliceHideoutBelief(config.police_hideout, config.eps),
            ]
        )

    @property
    def readsBelief(self) -> bool:
        return any(s.readsBelief for s in self.shapers)

    def __call__(self, agent: Side, game) -> float:
        return float(sum(s(game) for s in self.shapers if s.side == agent))
