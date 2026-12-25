"""The research tests' parts: toy studies (the toy chase's, two-sided, and
tic-tac-toe's, symmetric), their run configs, and fixed scores."""

from pathlib import Path
from typing import Any

from thoth.agents.paths import portable
from thoth.core.game import Game
from thoth.core.side import Side
from thoth.research.harness import Harness
from thoth.research.judge import Judge
from thoth.research.league_rules import LeagueRules
from thoth.research.models import Attempt, Job
from thoth.research.run_length import RunLength
from thoth.research.study import Study
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord
from toychase.toy import GAME, TICTACTOE

LENGTH = RunLength(budget=512, patience=0, evalEvery=256, evalGames=4)  # every toy run's
RULES = LeagueRules(after=2, generations=1, mainBudget=256, exploiterBudget=128)
GAMES = 400  # each member's, in a fixed score: enough to tell 10 points apart


def harnessOf(game: Game) -> Harness:
    return Harness(game=game.name, benchmark=1, totalBudget=10_000, promoteAt=0.8, run=LENGTH, league=RULES)


TOY_BENCHMARK = Benchmark(
    "toy",
    1,
    {"runner": (WeightedOpponent("greedy"), WeightedOpponent("random")), "chaser": (WeightedOpponent("random"),)},
    games=4,
)
TICTACTOE_BENCHMARK = Benchmark("tictactoe", 1, {"cross": (WeightedOpponent("random"),)}, games=4)


def toyStudy(folder: Path) -> Study:
    """The toy chase's study, in `folder`."""
    return Study(StudySetup(GAME, harnessOf(GAME), TOY_BENCHMARK, folder / "toy"))


def tictactoeStudy(folder: Path) -> Study:
    """Tic-tac-toe's study, one population, in `folder`."""
    return Study(StudySetup(TICTACTOE, harnessOf(TICTACTOE), TICTACTOE_BENCHMARK, folder / "tictactoe"))


def runTable(
    label: str, *, side: str = "runner", game: str = "toy", extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A tiny run config of the toy chase (or of `game`) as its file's table,
    of the harness's length, with the `extra` top-level keys."""
    ppo = {"budget": LENGTH.budget, "eval-every": LENGTH.evalEvery, "patience": LENGTH.patience}
    table = {
        "game": game,
        "side": side,
        "run-label": label,
        "eval-games": LENGTH.evalGames,
        "envs": 1,
        "seed": 0,
        side: {"ppo": ppo | {"collect-steps": 256, "buffer": 256}, "actor": {"net": "mlp", "hidden": 8}},
    }
    if game == "toy":
        table["episode"] = "short"
    return table | (extra or {})


def scored(ruler: BenchmarkRuler, agent: str, side: Side, rate: float, *, fresh: bool = False) -> str:
    """`agent`'s score as `side` fixed in its cache: `rate` against every member of its pool; the agent."""
    pool = ruler.benchmark.pool(ruler.game, side)
    members = {member.label: WinRecord(rate * GAMES, GAMES) for member in pool}
    BenchmarkScore(agent, side.value, ruler.benchmark.version, fresh, members).save(
        ruler.scoreFile(agent, side, fresh=fresh)
    )
    return agent


def doneJob(study: Study, table: dict[str, Any], decisions: int = 512, **added: Any) -> Job:
    """A job added, claimed and done."""
    job = study.add(table, **added)
    study.queue.claimed(job.label, "a test")
    study.queue.finish(job.label, decisions)
    return study.queue.job(job.label)


def attempted(study: Study, ruler: BenchmarkRuler, label: str, rate: float, side: Side) -> Attempt:
    """A run job done whose last network scores `rate` as `side`, judged by the keep rule."""
    job = doneJob(study, runTable(label, side=side.value, game=study.setup.game.name))
    scored(ruler, portable(study.setup.runsFolder / label / "last.pt"), side, rate)
    (attempt,) = Judge(study, ruler).judged(job)
    return attempt
