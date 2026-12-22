"""Pluggable rewards (doc/rl-review.md R5, B2).
outcome:  zero-sum, +1 for the winner and -1 for the loser, at game end (the env).
shaping:  potential-based, F = phi(next decision) - phi(this decision), which
          speeds up learning without changing which strategy is best. At the end
          of every night phi returns to its value at the side's first decision
          of the night, so a night's shaping adds up to zero: it moves reward
          earlier, never adds any (core/turn_based_env.py). Each shaping function is a `Shaper`
          (env/rl/shaping/); a side's phi is the sum of its shapers.
"""

from collections.abc import Iterable

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.engine import Engine
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping import (
    JackHideoutDistance,
    PoliceHideoutBelief,
    PoliceJackDistance,
    PoliceLocationBelief,
    PoliceRouteDistance,
    Shaper,
)
from whitechapel.env.rl.side import Side


class Potentials:
    """The shapers of both sides; `potentials(side, game)` is that side's phi."""

    def __init__(self, shapers: Iterable[Shaper]):
        self.shapers: list[Shaper] = [s for s in shapers if s.weight]

    @classmethod
    def fromConfig(cls, config: RewardConfig, graphFacade: GraphFacade) -> "Potentials":
        """The default shapers, weighted by the config (a weight of 0 leaves one out)."""
        return cls(
            [
                JackHideoutDistance(config.jackDistance, graphFacade),
                PoliceJackDistance(config.policeDistance, graphFacade),
                PoliceRouteDistance(config.policeRoute, graphFacade),
                PoliceLocationBelief(config.policeLocation, config.eps),
                PoliceHideoutBelief(config.policeHideout, config.eps),
            ]
        )

    @property
    def readsBelief(self) -> bool:
        return any(s.readsBelief for s in self.shapers)

    def __call__(self, agent: Side, game: Engine) -> float:
        return float(sum(s(game) for s in self.shapers if s.side == agent))
