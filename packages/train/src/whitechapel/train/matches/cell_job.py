from collections.abc import Iterator
from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.match_job import MatchJob, seated
from whitechapel.train.matches.match_player import MatchPlayer


@dataclass(frozen=True)
class CellJob:
    """A player's games in a cell (SharedGames): `games` whole games, from seed `seed` on."""

    player: str
    cell: GameCell
    games: int
    seed: int

    def matchJob(self) -> MatchJob:
        return MatchJob(*seated(self.player, self.cell.opponent, mineFirst=self.cell.mineFirst), self.games, self.seed)


def playCellJobs(
    game: Game, jobs: list[CellJob], playMatches: MatchPlayer, workers: int
) -> Iterator[tuple[CellJob, float, int]]:
    """The jobs played, `workers` at a time, each yielded as it finishes: the
    job, its player's wins (a draw counting half) and its games."""
    byMatch = {job.matchJob(): job for job in jobs}
    for match, tally in playMatches(game, list(byMatch), workers):
        job = byMatch[match]
        yield job, tally.winsOf(game.sides[0] if job.cell.mineFirst else game.sides[1]), tally.games
