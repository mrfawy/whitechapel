from dataclasses import dataclass, field

from whitechapel.core.game import Game
from whitechapel.train.matches import matches
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.kept_games import KeptGames
from whitechapel.train.matches.match_job import seatings
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.matchup import Matchup
from whitechapel.train.matches.paired_rule import PairedRule
from whitechapel.train.matches.shared_games import SharedGames, decided

CELL_SEEDS = 1_000_000  # each cell's games (an opponent, a seating) on seeds of their own


@dataclass(frozen=True)
class PairedTest:
    """Plays a candidate and an incumbent on the same games (the same opponents,
    seats and seeds) by the paired rule (`rule`): a batch at a time until the
    signal is clear, with a cap. Its games are played by `play`, `workers` at a
    time, and kept in memory: the match probe's, and a league run's verdict."""

    rule: PairedRule = PairedRule()
    workers: int = 4
    play: MatchPlayer = field(default=matches.playJobs)

    def run(self, game: Game, matchup: Matchup) -> Comparison:
        test = SharedGames((matchup.candidate, matchup.incumbent), cellsOf(game, matchup))
        [answer] = decided(KeptGames(game, self.play, self.workers), [test], self.rule)
        return answer


def cellsOf(game: Game, matchup: Matchup) -> tuple[GameCell, ...]:
    """Each opponent from each seating of the population, its weight split evenly
    between them, each cell on seeds of its own."""
    ways = seatings(game, matchup.population)
    cells = []
    for opponent, weight in zip(matchup.opponents, matchup.weights, strict=True):
        for first in ways:
            cells.append(GameCell(opponent, first, weight / len(ways), matchup.seed + CELL_SEEDS * len(cells)))
    return tuple(cells)
