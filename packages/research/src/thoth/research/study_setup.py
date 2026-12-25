from dataclasses import dataclass
from pathlib import Path

from thoth.core.game import Game
from thoth.research.constraints import Constraints
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler

RUNS, LEAGUES = "runs", "leagues"  # a study's job folders, a folder per job named by its label


@dataclass(frozen=True)
class StudySetup:
    """What a study is made of, apart from its records: the game, the game's
    benchmark, and the study's folder (training/research/<game>/), whose
    runs/ and leagues/ hold its jobs' folders, each named by the job's label.
    Its constraints and the benchmark's active pool are read from their files
    each time they are asked for, so a job starts under them as they are then."""

    game: Game
    benchmark: Benchmark
    folder: Path

    @property
    def runsFolder(self) -> Path:
        return self.folder / RUNS

    @property
    def leaguesFolder(self) -> Path:
        return self.folder / LEAGUES

    def constraints(self) -> Constraints:
        """The study's constraints, as their file holds them now."""
        return Constraints.forGame(self.game)

    def ruler(self, workers: int) -> BenchmarkRuler:
        """The benchmark's ruler on its active pool as the benchmark's log says
        it is now, measuring in `workers` processes."""
        return BenchmarkRuler(self.game, ActivePool.of(self.benchmark), workers)
