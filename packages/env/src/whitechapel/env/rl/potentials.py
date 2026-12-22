"""Pluggable rewards (doc/rl-review.md R5, B2).
outcome:  zero-sum, +1 for the winner and -1 for the loser, at game end (the env).
shaping:  potential-based, F = gamma * phi(next decision) - phi(this decision),
          which speeds up learning without changing which strategy is best.
          phi is 0 at the end of every night, so a night's shaping counts on
          its own (env/rl/env.py). Each shaping function is a `Shaper`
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
    """The shapers of both sides; `potentials(side, game)` is that side's phi,
    and `parts(side, game)` the same by shaper."""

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

    def parts(self, agent: Side, game: Engine) -> dict[str, float]:
        """The side's phi by shaper name (shapers of one name summed): its parts add up to `self(agent, game)`."""
        parts: dict[str, float] = {}
        for shaper in self.shapers:
            if shaper.side == agent:
                parts[shaper.name] = parts.get(shaper.name, 0.0) + shaper(game)
        return parts
