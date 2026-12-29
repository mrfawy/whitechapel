"""The study report's tests' parts: the toy chase's benchmark, its version 0
solved, and agents saved as runs save them and measured at a fixed rate."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from packages.research.tests.study_parts import toyStudy
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.research.study import Study
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.entrant import Entrant
from thoth.train.estimate import Estimate
from thoth.train.testing.fixed_scores import fixedScore
from thoth.train.win_record import WinRecord
from toychase.toy import GAME
from toychase.toy_side import ToySide

BENCHMARK = 'games = 4\n[anchors]\nrunner = ["greedy", "random"]\nchaser = ["random", "greedy"]\n'
# the anchors' table: each side's greedy dominates its random, so each side's mix is its greedy
ANCHORS_TABLE = {("greedy", "random"): 4, ("greedy", "greedy"): 2, ("random", "random"): 2, ("random", "greedy"): 0}


def writeBenchmark() -> None:
    path = Benchmark.path("toy")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(BENCHMARK)


def opened() -> BenchmarkStore:
    return BenchmarkStore(Benchmark.load(GAME))


@contextmanager
def solvedStudy(folder: Path) -> Iterator[Study]:
    """The toy chase's study, its benchmark's version 0 solved."""
    writeBenchmark()
    with opened() as store:
        for (runner, chaser), wins in ANCHORS_TABLE.items():
            store.addMatches(Contestant("runner", runner), [(Contestant("chaser", chaser), WinRecord(wins, 4))])
        BenchmarkRuler(GAME, store, 1).completeVersion()
    with toyStudy(folder) as studied:
        yield studied


def lastOf(study: Study, label: str) -> str:
    return portable(study.setup.runsFolder / label / "last.pt")


def savedAgent(study: Study, label: str) -> str:
    """The job's agent, saved as its run would; its path."""
    return savedAt(study.setup.runsFolder / label / "last.pt")


def savedAt(path: Path) -> str:
    """A runner's network saved at `path`; its path from the root."""
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    return portable(path)


def promoted(study: Study, label: str, rate: float) -> str:
    """The job's agent (saved already) made a member in a new version, its
    match against each chaser member won at `rate`; the agent."""
    return promotedFrom(label, lastOf(study, label), rate)


def promotedFrom(source: str, agent: str, rate: float) -> str:
    """The agent (saved already) made a member in a new version whose source
    is `source`, its match against each chaser member won at `rate`; the agent."""
    with opened() as store:
        store.promote(source, {"runner": (Entrant(agent, Estimate(rate, 0.001)),)})
        for chaser in store.members()["chaser"]:
            store.addMatches(Contestant("runner", agent), [(Contestant("chaser", chaser), WinRecord(rate * 4, 4))])
        BenchmarkRuler(GAME, store, 1).completeVersion()
    return agent


def measuredAt(study: Study, label: str, rate: float) -> None:
    """The job's agent, saved as its run would, measured against the latest version's mix at `rate`."""
    agent = savedAgent(study, label)
    with opened() as store:
        fixedScore(BenchmarkRuler(GAME, store, 1), agent, ToySide.runner, rate)
