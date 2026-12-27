"""The toy chase's benchmark for the benchmark's tests: its config, its
anchors' table as the benchmark would have played it, and real matches recorded."""

from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.matches import matches
from thoth.train.win_record import WinRecord
from toychase.toy import GAME

TOY = Benchmark("toy", {"runner": ("greedy", "random"), "chaser": ("random", "greedy")}, games=4, seed=3)
# the anchors' table: a greedy runner beats a random chaser and is even with a greedy one, a random
# runner is even with a random chaser and never escapes a greedy one; so each side's mix is its greedy
TOY_TABLE = {("greedy", "random"): 4, ("greedy", "greedy"): 2, ("random", "random"): 2, ("random", "greedy"): 0}


class RecordedMatches:
    """The real matches, each job recorded."""

    def __init__(self):
        self.jobs = []

    def __call__(self, game, jobs, workers):
        self.jobs += jobs
        yield from matches.playJobs(game, jobs, 1)


def anchorsPlayed(store: BenchmarkStore) -> None:
    """The toy anchors' matches, in the store as the benchmark would have played them."""
    for (runner, chaser), wins in TOY_TABLE.items():
        store.addMatches(Contestant("runner", runner), [(Contestant("chaser", chaser), WinRecord(wins, 4))])


def toyRuler(store: BenchmarkStore, played=matches.playJobs) -> BenchmarkRuler:
    """The toy benchmark's ruler, its anchors' matches played and version 0's mix solved."""
    anchorsPlayed(store)
    ruler = BenchmarkRuler(GAME, store, 1, played)
    ruler.completeVersion()
    return ruler
