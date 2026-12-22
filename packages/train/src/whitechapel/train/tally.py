from dataclasses import dataclass, field

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side


@dataclass
class Tally:
    """Finished games counted: how many, each side's wins (by its `value`), the
    draws, and how many met each of the game's own metrics. A draw counts half a
    win for each side. A training run's test envs keep one each, and a match
    returns one."""

    games: int = 0
    wins: dict[str, int] = field(default_factory=dict)
    hits: dict[str, int] = field(default_factory=dict)
    draws: int = 0

    def add(self, end: EpisodeEnd) -> None:
        self.games += 1
        if end.winner is None:
            self.draws += 1
        else:
            self.wins[end.winner.value] = self.wins.get(end.winner.value, 0) + 1
        for metric in end.hits:
            self.hits[metric] = self.hits.get(metric, 0) + 1

    def __add__(self, other: "Tally") -> "Tally":
        return Tally(
            self.games + other.games,
            {k: self.wins.get(k, 0) + other.wins.get(k, 0) for k in self.wins.keys() | other.wins.keys()},
            {k: self.hits.get(k, 0) + other.hits.get(k, 0) for k in self.hits.keys() | other.hits.keys()},
            self.draws + other.draws,
        )

    def winsOf(self, side: Side) -> float:
        """`side`'s wins, a draw counting half."""
        return self.wins.get(side.value, 0) + self.draws / 2

    def rate(self, metric: str, side: Side) -> float:
        """`side`'s win rate (WIN), or the share of games that met `metric`; 0 before any game."""
        if not self.games:
            return 0.0
        count = self.winsOf(side) if metric == WIN else self.hits.get(metric, 0)
        return count / self.games
