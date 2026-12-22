from dataclasses import dataclass, field

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side


@dataclass
class LearnerTally:
    """A learner's finished games, from its point of view whichever seat it
    played: how many, its points (a win 1, a draw half), and how many met each
    of the game's own metrics. A training run's test envs keep one each."""

    games: int = 0
    points: float = 0.0
    hits: dict[str, int] = field(default_factory=dict)

    def add(self, end: EpisodeEnd, seat: Side) -> None:
        """A game the learner played from `seat`."""
        self.games += 1
        self.points += 0.5 if end.winner is None else float(end.winner == seat)
        for metric in end.hits:
            self.hits[metric] = self.hits.get(metric, 0) + 1

    def __add__(self, other: "LearnerTally") -> "LearnerTally":
        return LearnerTally(
            self.games + other.games,
            self.points + other.points,
            {k: self.hits.get(k, 0) + other.hits.get(k, 0) for k in self.hits.keys() | other.hits.keys()},
        )

    def rate(self, metric: str) -> float:
        """The learner's win rate (WIN), or the share of games that met `metric`; 0 before any game."""
        if not self.games:
            return 0.0
        return (self.points if metric == WIN else self.hits.get(metric, 0)) / self.games
