from collections.abc import Sequence
from dataclasses import dataclass

from whitechapel.train.matches.cell_book import CellBook
from whitechapel.train.matches.cell_job import CellJob
from whitechapel.train.matches.cell_records import CellRecords
from whitechapel.train.matches.comparison import Comparison
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.stopping_rule import StoppingRule


@dataclass(frozen=True)
class SharedGames:
    """Players (specs) playing the same games: in each cell (an opponent from a
    seating) every player plays the same seeds, so their records differ only by
    how they play. The games go on a batch at a time until a stopping rule has
    its answer (the paired rule for two players, the precision rule for one;
    `decided`), each batch given out by the cells' weights: each next game to the
    cell furthest below its share, so a cell's games never fall behind a smaller
    total's. Where the games are kept is a CellBook: in memory, or the league's
    matches, from which a test goes on after a crash."""

    players: tuple[str, ...]
    cells: tuple[GameCell, ...]

    def __post_init__(self):
        if not self.players or not self.cells or any(c.weight <= 0 for c in self.cells):
            raise ValueError("shared games need players, and cells with a share of the games each")

    def records(self, book: CellBook) -> list[CellRecords]:
        """Each player's records cell by cell, in the players' order."""
        return [CellRecords(tuple(book.record(p, c) for c in self.cells)) for p in self.players]

    def nextJobs(self, book: CellBook, rule: StoppingRule) -> list[CellJob]:
        """The games to play next: those a crash left a player short of, else the
        rule's next batch; none once the rule has its answer."""
        played = self._played(book)
        evening = self._upTo(book, played)
        if evening:
            return evening
        records = self.records(book)
        if rule.judged(records) is not None:
            return []
        more = rule.nextBatch(records[0].total.games)
        if more <= 0:
            raise ValueError("the rule asks for more games and allows none")
        return self._upTo(book, self._shared(played, more))

    def _played(self, book: CellBook) -> list[int]:
        """Each cell's games so far: the most any player has played there."""
        return [max(book.record(p, cell).games for p in self.players) for cell in self.cells]

    def _shared(self, played: list[int], games: int) -> list[int]:
        """Each cell's games once `games` more are given out by weight."""
        counts, total = list(played), sum(c.weight for c in self.cells)
        for _ in range(games):
            after = sum(counts) + 1
            cell = max(range(len(counts)), key=lambda i: self.cells[i].weight * after / total - counts[i])
            counts[cell] += 1
        return counts

    def _upTo(self, book: CellBook, counts: list[int]) -> list[CellJob]:
        """Every player's games up to `counts` in each cell, each going on from its last seed there."""
        jobs = []
        for cell, count in zip(self.cells, counts, strict=True):
            for player in self.players:
                done = book.record(player, cell).games
                if done < count:
                    jobs.append(CellJob(player, cell, count - done, cell.seed + done))
        return jobs


def decided(book: CellBook, tests: Sequence[SharedGames], rule: StoppingRule) -> list[Comparison]:
    """Each test's answer by `rule`, in the tests' order: their batches played
    together, a round at a time, and kept in `book`."""
    while jobs := _nextRound(book, tests, rule):
        book.play(jobs)
    return [_answer(book, test, rule) for test in tests]


def _answer(book: CellBook, test: SharedGames, rule: StoppingRule) -> Comparison:
    answer = rule.judged(test.records(book))
    if answer is None:  # a test asks for games until it has its answer
        raise ValueError(f"{test.players} have no answer and ask for no games")
    return answer


def _nextRound(book: CellBook, tests: Sequence[SharedGames], rule: StoppingRule) -> list[CellJob]:
    jobs = []
    for test in tests:
        jobs += test.nextJobs(book, rule)
    return jobs
