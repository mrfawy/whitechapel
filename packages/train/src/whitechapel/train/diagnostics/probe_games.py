import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from whitechapel.core.population import Population
from whitechapel.train.diagnostics.game_seating import GameSeating
from whitechapel.train.workers import inWorkers, oneThread

R = TypeVar("R")  # a game's result


@dataclass(frozen=True)
class ProbeGames:
    """The games a probe plays (critic_probe.py, agreement_probe.py,
    reward_breakdown.py): its player (a spec: a checkpoint, or a bot's name) on
    each seat of its population in turn, against an opponent drawn per game by
    `weights` from `opponents` (specs), on seeds `seed`, `seed + 1`, ..."""

    population: Population
    player: str
    opponents: tuple[str, ...]
    weights: tuple[float, ...]
    games: int
    seed: int

    def __post_init__(self):
        if not self.opponents or len(self.weights) != len(self.opponents):
            raise ValueError(f"{len(self.opponents)} opponents and {len(self.weights)} weights: one weight each")
        if self.games < 1:
            raise ValueError(f"{self.games} games: a probe plays at least one")

    def seatings(self) -> list[GameSeating]:
        """Each game's seat, opponent and seed, the same for the same seed."""
        draw = random.Random(self.seed)
        seats = self.population.seats
        opponents = draw.choices(self.opponents, self.weights, k=self.games)
        return [GameSeating(seats[g % len(seats)], opponents[g], self.seed + g) for g in range(self.games)]

    def played(self, work: Callable[[GameSeating], R], workers: int) -> list[R]:
        """Each game's result (`work` of its seating), in the games' order,
        `workers` games at a time in worker processes."""
        seatings = self.seatings()
        results = dict(inWorkers(work, seatings, workers, oneThread))
        return [results[seating] for seating in seatings]
