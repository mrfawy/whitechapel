from abc import ABC, abstractmethod

from whitechapel.env.engine import Engine


class Shaper(ABC):
    """One shaping formula for one side (doc/rl-review.md R5): its potential
    phi(game) is `scaleFactor() * formula(game)`. The env turns potentials into
    rewards, F = phi(next decision) - phi(this decision), and over every night
    the shaping adds up to zero (core/turn_based_env.py), so it speeds up
    learning without changing which strategy is best or what a game totals.

    A subclass registers itself by side and name (shaper_registry.py:
    `@SHAPERS.register(Side.police, "formation")`), so a run's RewardConfig names
    it; it says its formula, made of the terms (terms.py), and its size, a
    constant with the reason for it beside it. A side's rewards are shaped by
    the one shaper its RewardConfig names."""

    def potential(self, game: Engine) -> float:
        """phi of this game state: the formula at its size."""
        return float(self.scaleFactor() * self.formula(game))

    @abstractmethod
    def scaleFactor(self) -> float:
        """The formula's size in the side's rewards, next to the outcome's 1."""

    @abstractmethod
    def formula(self, game: Engine) -> float:
        """The unscaled potential of this game state."""
