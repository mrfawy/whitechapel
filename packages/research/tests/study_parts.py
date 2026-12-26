"""The research tests' parts: toy studies (the toy chase's, two-sided, and
tic-tac-toe's, symmetric), their constraints, their run configs, and fixed
scores."""

from pathlib import Path
from typing import Any

from thoth.agents.paths import portable
from thoth.core.game import Game
from thoth.core.side import Side
from thoth.research import paths
from thoth.research.judge import Judge
from thoth.research.league_job_type import LeagueJobType
from thoth.research.models import Attempt, Job
from thoth.research.run_job_type import RunJobType
from thoth.research.study import Study
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.testing.fixed_scores import fixedScore
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.toy import GAME, TICTACTOE

BUDGET, EVAL_EVERY, EVAL_GAMES = 512, 256, 4  # every toy run's

TOY_BENCHMARK = Benchmark(
    "toy",
    {"runner": (WeightedOpponent("greedy"), WeightedOpponent("random")), "chaser": (WeightedOpponent("random"),)},
    games=4,
)
TICTACTOE_BENCHMARK = Benchmark("tictactoe", {"cross": (WeightedOpponent("random"),)}, challengers=1, games=4)


def writeConstraints(game: Game, train: str = "", league: str = "") -> None:
    """The study's constraints files: over its run jobs `train`'s keys, over its league jobs `league`'s."""
    folder = paths.CONSTRAINTS / game.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RunJobType.constraintsFile).write_text(train)
    (folder / LeagueJobType.constraintsFile).write_text(league)


def toyStudy(folder: Path) -> Study:
    """The toy chase's study, in `folder`, constraining nothing."""
    writeConstraints(GAME)
    return Study(StudySetup(GAME, TOY_BENCHMARK, folder / "toy"))


def tictactoeStudy(folder: Path) -> Study:
    """Tic-tac-toe's study, one population, in `folder`, constraining nothing."""
    writeConstraints(TICTACTOE)
    return Study(StudySetup(TICTACTOE, TICTACTOE_BENCHMARK, folder / "tictactoe"))


def runTable(
    label: str, *, side: str = "runner", game: str = "toy", extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A tiny run config of the toy chase (or of `game`) as its file's table,
    with the `extra` top-level keys."""
    ppo = {"budget": BUDGET, "eval-every": EVAL_EVERY, "patience": 0}
    table = {
        "game": game,
        "side": side,
        "run-label": label,
        "eval-games": EVAL_GAMES,
        "envs": 1,
        "seed": 0,
        side: {"ppo": ppo | {"collect-steps": 256, "buffer": 256}, "actor": {"net": "mlp", "hidden": 8}},
    }
    if game == "toy":
        table["episode"] = "short"
    return table | (extra or {})


def doneJob(study: Study, table: dict[str, Any], decisions: int = BUDGET, **added: Any) -> Job:
    """A job added, claimed and done."""
    job = study.add(table, **added)
    study.queue.claimed(job.label, "a test")
    study.queue.finish(job.label, decisions)
    return study.queue.job(job.label)


def attempted(study: Study, ruler: BenchmarkRuler, label: str, rate: float, side: Side) -> Attempt:
    """A run job done whose last network scores `rate` as `side`, judged by the keep rule."""
    job = doneJob(study, runTable(label, side=side.value, game=study.setup.game.name))
    fixedScore(ruler, portable(study.setup.runsFolder / label / "last.pt"), side, rate)
    (attempt,) = Judge(study, ruler).judged(job)
    return attempt
