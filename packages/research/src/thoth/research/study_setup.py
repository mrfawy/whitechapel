from dataclasses import dataclass
from pathlib import Path

from thoth.core.game import Game
from thoth.research.harness import Harness
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler

RUNS, LEAGUES = "runs", "leagues"  # a study's job folders, a folder per job named by its label


@dataclass(frozen=True)
class StudySetup:
    """What a study is made of, apart from its records: the game, its harness,
    the benchmark version the harness names, and the study's folder
    (training/research/<game>/), whose runs/ and leagues/ hold its jobs'
    folders, each named by the job's label."""

    game: Game
    harness: Harness
    benchmark: Benchmark
    folder: Path

    @property
    def runsFolder(self) -> Path:
        return self.folder / RUNS

    @property
    def leaguesFolder(self) -> Path:
        return self.folder / LEAGUES

    def ruler(self, workers: int) -> BenchmarkRuler:
        """The benchmark's ruler, measuring in `workers` processes."""
        return BenchmarkRuler(self.game, self.benchmark, workers)
