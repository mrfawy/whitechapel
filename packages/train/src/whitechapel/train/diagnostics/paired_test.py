import math
from dataclasses import dataclass, field

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.diagnostics.comparison import Comparison
from whitechapel.train.diagnostics.difference import Difference
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, seated, seatings, shareOf
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.win_record import WinRecord

CELL_SEEDS = 1_000_000  # each cell's games (an opponent, a seating) on seeds of their own


@dataclass(frozen=True)
class Matchup:
    """What a paired test compares: a candidate and an incumbent (specs) of a
    population, against the same opponents (specs), from the same seed on."""

    population: Population
    candidate: str
    incumbent: str
    opponents: tuple[str, ...]
    seed: int


@dataclass(frozen=True)
class PairedTest:
    """Plays a candidate and an incumbent on the same games (the same opponents,
    seats and seeds), a batch at a time, until the signal is clear
    (doc/diagnostics.md, "The match probe"): their difference beyond the noise
    either way (better or worse), or the noise below `margin` with no difference
    beyond it (level), or `maxPairs` games each (level: no difference worth
    finding). The noise is two standard errors of the difference, counted as if
    the games weren't paired: the same games make it smaller than it says."""

    batch: int = 40
    margin: float = 0.05
    maxPairs: int = 400
    workers: int = 4
    play: MatchPlayer = field(default=matches.playJobs)

    def run(self, game: Game, matchup: Matchup) -> Comparison:
        candidate = incumbent = WinRecord(0, 0)
        done: dict[tuple[str, bool], int] = {}  # games played per cell (an opponent, a seating)
        while candidate.games < self.maxPairs:
            size = min(self.batch, self.maxPairs - candidate.games)
            won, done = self._batch(game, matchup, size, done)
            candidate, incumbent = candidate + won[matchup.candidate], incumbent + won[matchup.incumbent]
            verdict = _verdict(candidate, incumbent, self.margin)
            if verdict is not None:
                return verdict
        return Comparison(candidate, incumbent, _noise(candidate, incumbent), Difference.level, "the cap")

    def _batch(
        self, game: Game, matchup: Matchup, size: int, done: dict[tuple[str, bool], int]
    ) -> tuple[dict[str, WinRecord], dict[tuple[str, bool], int]]:
        """`size` more games each, split over the cells; each cell goes on from its last seed."""
        ways = seatings(game, matchup.population)
        cells = [(o, first) for o in matchup.opponents for first in ways]
        jobs: dict[MatchJob, tuple[str, bool]] = {}
        after = dict(done)
        for i, (opponent, first) in enumerate(cells):
            games = shareOf(size, len(cells), i)
            seed = matchup.seed + CELL_SEEDS * i + done.get((opponent, first), 0)
            for player in (matchup.candidate, matchup.incumbent):
                if games:
                    jobs[MatchJob(*seated(player, opponent, mineFirst=first), games, seed)] = (player, first)
            after[(opponent, first)] = done.get((opponent, first), 0) + games
        won = {matchup.candidate: WinRecord(0, 0), matchup.incumbent: WinRecord(0, 0)}
        for job, result in self.play(game, list(jobs), self.workers):
            player, first = jobs[job]
            won[player] += WinRecord(result.winsOf(game.sides[0] if first else game.sides[1]), result.games)
        return won, after


def _noise(candidate: WinRecord, incumbent: WinRecord) -> float:
    return NOISE_Z * math.sqrt(candidate.estimate().variance + incumbent.estimate().variance)


def _verdict(candidate: WinRecord, incumbent: WinRecord, margin: float) -> Comparison | None:
    """The answer once the signal is clear; None while it isn't."""
    noise, gap = _noise(candidate, incumbent), candidate.rate - incumbent.rate
    if abs(gap) > noise:
        better = Difference.better if gap > 0 else Difference.worse
        return Comparison(candidate, incumbent, noise, better, "the signal was clear")
    if noise < margin:
        return Comparison(candidate, incumbent, noise, Difference.level, "level within the margin")
    return None
