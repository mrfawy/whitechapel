from dataclasses import dataclass

from whitechapel.core.population import Population


@dataclass(frozen=True)
class ProbeJob:
    """A probe of one run (PolicyProbe): its population, its start and end networks
    (checkpoints), the opponents its end network plays (specs, drawn by
    `weights`), and the games and their first seed."""

    population: Population
    start: str
    end: str
    opponents: tuple[str, ...]
    weights: tuple[float, ...]
    games: int
    seed: int
