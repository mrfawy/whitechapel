"""Players on the same games (train/matches/shared_games.py): their cells, their
batches by weight, and going on after a crash."""

from whitechapel.core.testing.present import present
from whitechapel.train.matches.cell_job import CellJob
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.paired_rule import PairedRule
from whitechapel.train.matches.precision_rule import PrecisionRule
from whitechapel.train.matches.shared_games import SharedGames, decided
from whitechapel.train.win_record import WinRecord

GREEDY = GameCell("greedy", mineFirst=True, weight=2.0, seed=100)
RANDOM = GameCell("random", mineFirst=True, weight=1.0, seed=200)


class Book:
    """A CellBook whose players win a fixed share of every game; records every job."""

    def __init__(self, shares: dict[str, float]):
        self.shares, self.records, self.jobs = shares, {}, []

    def record(self, player: str, cell: GameCell) -> WinRecord:
        return self.records.get((player, cell), WinRecord(0, 0))

    def play(self, jobs: list[CellJob]) -> None:
        self.jobs.append(jobs)
        for job in jobs:
            won = WinRecord(round(self.shares[job.player] * job.games), job.games)
            self.records[(job.player, job.cell)] = self.record(job.player, job.cell) + won


def test_a_batch_goes_to_the_cells_by_weight_and_each_cell_goes_on_from_its_seeds():
    book = Book({"new": 0.5, "old": 0.5})
    [answer] = decided(book, [SharedGames(("new", "old"), (GREEDY, RANDOM))], PairedRule(batch=6, margin=0.0, cap=12))
    assert answer.stopped == "the cap"
    first, second = book.jobs
    assert {(j.player, j.cell.opponent, j.games, j.seed) for j in first} == {
        ("new", "greedy", 4, 100),
        ("old", "greedy", 4, 100),
        ("new", "random", 2, 200),
        ("old", "random", 2, 200),
    }
    assert {(j.player, j.cell.opponent, j.seed) for j in second} == {
        ("new", "greedy", 104),
        ("old", "greedy", 104),
        ("new", "random", 202),
        ("old", "random", 202),
    }


def test_after_a_crash_a_player_short_of_games_catches_up_before_the_next_batch():
    book = Book({"new": 0.9, "old": 0.3})
    book.records[("new", GREEDY)] = WinRecord(9, 10)  # the incumbent's games were lost with the crash
    test = SharedGames(("new", "old"), (GREEDY,))
    catchUp = test.nextJobs(book, PairedRule(batch=10))
    assert [(j.player, j.games, j.seed) for j in catchUp] == [("old", 10, 100)]
    [answer] = decided(book, [test], PairedRule(batch=10))
    assert answer.candidate.games == present(answer.incumbent).games


def test_several_tests_play_their_batches_together_until_each_has_its_answer():
    book = Book({"lopsided": 1.0, "even": 0.5})
    tests = [SharedGames((player,), (GREEDY,)) for player in ("lopsided", "even")]
    lopsided, even = decided(book, tests, PrecisionRule(batch=10, precision=0.22, cap=40))
    assert (lopsided.candidate.games, even.candidate.games) == (10, 20)
    assert [len(batch) for batch in book.jobs] == [2, 1]  # both in the first round, the even one alone after
