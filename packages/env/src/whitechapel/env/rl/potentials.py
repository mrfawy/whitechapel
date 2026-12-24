"""Pluggable rewards (doc/rl-review.md R5, B2).
outcome:  zero-sum, +1 for the winner and -1 for the loser, at game end (the env).
shaping:  potential-based, F = phi(next decision) - phi(this decision), which
          speeds up learning without changing which strategy is best. At the end
          of every night phi returns to its value at the side's first decision
          of the night, so a night's shaping adds up to zero: it moves reward
          earlier, never adds any (core/turn_based_env.py). Each side's phi is
          the potential of the one shaper its RewardConfig names (env/rl/shaping/).
"""

from whitechapel.env.engine import Engine
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping import SHAPERS, Shaper
from whitechapel.env.rl.side import Side


class Potentials:
    """Each side's shaper; `potentials(side, game)` is that side's phi."""

    def __init__(self, config: RewardConfig):
        self.shapers: dict[Side, Shaper] = {side: SHAPERS.make(side, config.shaper(side)) for side in Side}

    def __call__(self, agent: Side, game: Engine) -> float:
        return self.shapers[agent].potential(game)
