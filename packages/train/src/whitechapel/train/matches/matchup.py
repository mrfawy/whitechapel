from dataclasses import dataclass

from whitechapel.core.population import Population


@dataclass(frozen=True)
class Matchup:
    """What a paired test compares: a candidate and an incumbent (specs) of a
    population, against the same opponents (specs), each opponent with its
    share of the games (`weights`), from the same seed on."""

    population: Population
    candidate: str
    incumbent: str
    opponents: tuple[str, ...]
    weights: tuple[float, ...]
    seed: int

    def __post_init__(self):
        if self.candidate == self.incumbent:
            raise ValueError(f"{self.candidate} against itself: a paired test compares two players")
        if not self.opponents or len(self.weights) != len(self.opponents) or min(self.weights) <= 0:
            raise ValueError(
                f"{len(self.opponents)} opponents and {len(self.weights)} weights: one positive weight each"
            )
