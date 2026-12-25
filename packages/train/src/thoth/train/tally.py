from dataclasses import dataclass, field

from thoth.core.episode_end import DRAWN, EpisodeEnd
from thoth.core.metrics import WIN
from thoth.core.side import Side
from thoth.train.win_record import WinRecord


@dataclass
class Tally:
    """Finished games counted: how many, each side's wins (by its `value`), the
    draws, and how many met each of the game's own metrics. A match returns one."""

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

    def seenFrom(self, seat: Side, side: Side) -> "Tally":
        """The tally as `side`'s player counts it when it played `seat` (either
        seat of a symmetric game, whose seats are alike): the seat's wins as
        the side's, the other seat's as the other side's."""
        renamed = {seat.value: side.value, seat.opponent.value: side.opponent.value}
        return Tally(self.games, {renamed[k]: v for k, v in self.wins.items()}, dict(self.hits), self.draws)

    def winsOf(self, side: Side) -> int:
        return self.wins.get(side.value, 0)

    def scoreOf(self, side: Side) -> float:
        """`side`'s wins with every draw counted as half a win (EpisodeEnd.score)."""
        return self.winsOf(side) + DRAWN * self.draws

    def rate(self, metric: str, side: Side) -> float:
        """`side`'s win rate (WIN, a draw counting half), or the share of games
        that met `metric`; 0 before any game."""
        return self.record(metric, side).rate

    def record(self, metric: str, side: Side) -> WinRecord:
        """`side`'s record by `metric`: the games that went its way (WIN: its wins, a draw half) over all of them."""
        count = self.scoreOf(side) if metric == WIN else self.hits.get(metric, 0)
        return WinRecord(count, self.games)
