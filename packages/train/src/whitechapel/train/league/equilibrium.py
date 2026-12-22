from dataclasses import dataclass

from whitechapel.core.population import Population
from whitechapel.train.league.population_equilibrium import PopulationEquilibrium


@dataclass
class Equilibrium:
    """A Nash equilibrium of the league's meta-game, by population name and player id.

    `weights[population]`: that population's equilibrium mix (the opponent mix
    its opponents train against). `ratings[population]`: each player's win rate
    against its opponents' mix (Nash averaging: copies and weak players don't
    inflate it). `value`: the first population's win rate when every
    population plays its mix (a symmetric game's: one half)."""

    weights: dict[str, dict[int, float]]
    ratings: dict[str, dict[int, float]]
    value: float

    def of(self, population: Population) -> PopulationEquilibrium:
        """The population's mix and its players' ratings."""
        return PopulationEquilibrium(self.weights[population.name], self.ratings[population.name])
