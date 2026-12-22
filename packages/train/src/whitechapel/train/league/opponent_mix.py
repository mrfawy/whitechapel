from dataclasses import dataclass

from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Player


@dataclass(frozen=True)
class OpponentMix:
    """A learner's opponents: its opponent population's players and their
    weights by id (one drawn per game by weight)."""

    opponents: list[Player]
    weights: dict[int, float]

    def members(self) -> list[Player]:
        """The opponents in the mix (inMix), in the population's order."""
        return [o for o in self.opponents if inMix(self.weights.get(o.id, 0.0))]
