from dataclasses import dataclass

from thoth.core.side import Side
from thoth.train.estimate import Estimate
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Player
from thoth.train.league.registry import Registry
from thoth.train.rating_fit import RatingFit, Record
from thoth.train.win_record import WinRecord

BenchmarkName = tuple[str, str]  # a side's benchmark: its side's value and its name
LeagueAgent = int | BenchmarkName  # a player, by id, or a side's benchmark


@dataclass(frozen=True)
class LeagueRatings:
    """Every player of the league, and each side's benchmark, rated from all
    their games at once by the framework's one rating (train/rating_fit.py:
    Bradley-Terry on Elo's scale, the benchmark's), the first population's
    first pool player pinned at 0. In a two-sided game both sides are on the
    one scale, fitted together from their games against each other. A
    benchmark's games count as any player's do: every game the league plays
    is in the fit."""

    ratings: dict[LeagueAgent, Estimate]

    @classmethod
    def of(cls, registry: Registry, first: Side) -> "LeagueRatings":
        """The ratings of every game on record, `first` the game's first population."""
        pinned = registry.population.players(first)[0]
        played: list[Record[LeagueAgent]] = [
            (firstId, secondId, WinRecord(wins, games))
            for (firstId, secondId), (games, wins) in MatchTotals(registry.matches.all()).pairs.items()
        ]
        benchmarks: list[Record[LeagueAgent]] = [
            ((m.side, m.name), m.opponentId, WinRecord(m.wins, m.games)) for m in registry.benchmarks.all()
        ]
        return cls(RatingFit[LeagueAgent](pinned.id, played + benchmarks).ratings())

    def rating(self, player: Player) -> Estimate | None:
        """The player's rating; None before its first game."""
        return self.ratings.get(player.id)

    def benchmark(self, side: Side, name: str) -> Estimate | None:
        """The rating of the side's benchmark `name`; None before its first game."""
        return self.ratings.get((side.value, name))


def ratingText(rating: Estimate | None) -> str:
    """A rating with its noise, on Elo's scale ("-" before a player's first game)."""
    return f"{rating.value:.0f} ±{rating.margin:.0f}" if rating is not None else "-"
