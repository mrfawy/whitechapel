"""The research tests' parts: toy studies (the toy chase's, two-sided, and
tic-tac-toe's, symmetric), their constraints and their run configs."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from thoth.core.game import Game
from thoth.research.league_job_type import LeagueJobType
from thoth.research.models import Job
from thoth.research.run_job_type import RunJobType
from thoth.research.study import Study
from thoth.research.study_setup import StudySetup
from thoth.train import paths as trainPaths
from toychase.toy import GAME, TICTACTOE

BUDGET, EVAL_EVERY, EVAL_GAMES = 512, 256, 4  # every toy run's


def writeConstraints(game: Game, train: str = "", league: str = "") -> None:
    """The study's constraints files: over its run jobs `train`'s keys, over its league jobs `league`'s."""
    folder = trainPaths.STUDY_SETTINGS / game.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RunJobType.constraintsFile).write_text(train)
    (folder / LeagueJobType.constraintsFile).write_text(league)


def toyStudy(folder: Path, level: Callable[[], int] = lambda: 0) -> Study:
    """The toy chase's study, in `folder`, constraining nothing, at `level` (left out: 0)."""
    writeConstraints(GAME)
    return Study(StudySetup(GAME, folder / "toy"), level)


def tictactoeStudy(folder: Path) -> Study:
    """Tic-tac-toe's study, one population, in `folder`, constraining nothing."""
    writeConstraints(TICTACTOE)
    return Study(StudySetup(TICTACTOE, folder / "tictactoe"), lambda: 0)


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
