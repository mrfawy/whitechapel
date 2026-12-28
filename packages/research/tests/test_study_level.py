"""A study's level (research/study.py): its benchmark's version, each
promotion one more, read as a job is added or starts; 0 before its
benchmark has a store."""

from packages.research.tests.study_parts import writeConstraints
from thoth.research.study import Study
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.entrant import Entrant
from toychase.toy import GAME

TOY = Benchmark("toy", {"runner": ("greedy",), "chaser": ("random",)})


def test_a_study_without_a_benchmark_store_is_at_level_0_and_makes_none():
    writeConstraints(GAME)
    with Study.open("toy") as study:
        assert study.level() == 0
    assert not BenchmarkStore.path("toy").exists()


def test_each_promotion_of_the_benchmark_raises_the_studys_level():
    writeConstraints(GAME)
    with Study.open("toy") as study, BenchmarkStore(TOY) as store:
        assert study.level() == 0
        store.promote(None, {"runner": (Entrant("tracker-runner"),)})
        store.promote(None, {"chaser": (Entrant("tracker"),)})
        assert study.level() == 2
