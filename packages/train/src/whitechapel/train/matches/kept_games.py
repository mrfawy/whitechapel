from whitechapel.core.game import Game
from whitechapel.train.matches.cell_job import CellJob, playCellJobs
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.win_record import WinRecord


class KeptGames:
    """A CellBook in memory: the games of `game` played by `playMatches`,
    `workers` at a time, and kept until the test ends."""

    def __init__(self, game: Game, playMatches: MatchPlayer, workers: int):
        self.game, self.playMatches, self.workers = game, playMatches, workers
        self.records: dict[tuple[str, GameCell], WinRecord] = {}

    def record(self, player: str, cell: GameCell) -> WinRecord:
        return self.records.get((player, cell), WinRecord(0, 0))

    def play(self, jobs: list[CellJob]) -> None:
        for job, wins, games in playCellJobs(self.game, jobs, self.playMatches, self.workers):
            self.records[(job.player, job.cell)] = self.record(job.player, job.cell) + WinRecord(wins, games)
