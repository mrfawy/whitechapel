from whitechapel.train.league import match_seeds
from whitechapel.train.league.matchmaker import Matchmaker
from whitechapel.train.league.models import Player
from whitechapel.train.matches.cell_job import CellJob
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.match_job import seated
from whitechapel.train.win_record import WinRecord


class PoolGames:
    """A CellBook over the league's matches (train/matches/cell_book.py): the
    games of a generation's verdict are league matches, so the table, the
    strength plots, the standings and the deployment pick count them. A
    player's record in a cell is its matches against the cell's opponent, from
    the cell's seating, on the cell's seeds (POOL_CELL_SEEDS from its first), so
    a resumed verdict goes on from them. `players` and `opponents` are the
    league players the specs stand for: the judged ones and the fixed pool."""

    def __init__(self, matchmaker: Matchmaker, players: dict[str, Player], opponents: dict[str, Player]):
        self.matchmaker, self.players, self.opponents = matchmaker, players, opponents

    def record(self, player: str, cell: GameCell) -> WinRecord:
        first, second = self._seated(player, cell)
        seeds = range(cell.seed, cell.seed + match_seeds.POOL_CELL_SEEDS)
        games, firstWins = self.matchmaker.registry.matches.between(first.id, second.id, seeds)
        return WinRecord(firstWins if cell.mineFirst else games - firstWins, games)

    def play(self, jobs: list[CellJob]) -> None:
        self.matchmaker.play({job.matchJob(): self._seated(job.player, job.cell) for job in jobs})

    def _seated(self, player: str, cell: GameCell) -> tuple[Player, Player]:
        return seated(self.players[player], self.opponents[cell.opponent], mineFirst=cell.mineFirst)
