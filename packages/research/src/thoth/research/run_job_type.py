from pathlib import Path
from typing import Any

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import portable
from thoth.core.game import Game
from thoth.core.seats import populationOf
from thoth.core.side import Side
from thoth.research.checked_job import CheckedJob
from thoth.research.models import Job
from thoth.research.run_config import runConfig
from thoth.research.study_setup import StudySetup
from thoth.telemetry.evaluation_names import EVALUATION_NETWORKS
from thoth.train import train
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.evaluation import Evaluation
from thoth.train.run_outputs import LAST, TRACES, runEvaluations
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest


class RunJobType:
    """A run job: a run config (`make train`'s), with the study's run
    constraints laid over it (train_constraints.toml); its folder runs/<label>/ (the run's
    checkpoints, evaluations and traces), trained by train.run. It declares
    its budget."""

    constraintsFile = "train_constraints.toml"

    def parsed(self, game: Game, table: dict[str, Any]) -> TrainConfig:
        """The run its table describes."""
        return runConfig(game, table)

    def checked(self, setup: StudySetup, table: dict[str, Any]) -> CheckedJob:
        config = runConfig(setup.game, table)
        if not config.runLabel:
            raise ValueError("a run job is named by its run-label: give it one")
        return CheckedJob(config.runLabel, config.schedule.budget)

    def folder(self, setup: StudySetup, label: str) -> Path:
        return setup.runsFolder / label

    def execute(self, setup: StudySetup, job: Job) -> None:
        config = runConfig(setup.game, job.table)
        train.run(TrainRequest(game=setup.game, config=config, folder=self.folder(setup, job.label)))

    def decisions(self, setup: StudySetup, job: Job) -> int:
        """The decisions of its last evaluation, as its last checkpoint records them."""
        return Checkpoint.load(self.folder(setup, job.label) / LAST).meta["decisions"]

    def agents(self, setup: StudySetup, job: Job) -> list[tuple[Side, str]]:
        """Its last network, of its side's population."""
        side = populationOf(setup.game, runConfig(setup.game, job.table).side)
        return [(side, portable(self.folder(setup, job.label) / LAST))]

    def afterJudged(self, setup: StudySetup, job: Job, ruler: BenchmarkRuler) -> None:
        """Nothing: a run's agent is judged, and that is all."""

    def brief(self, setup: StudySetup, job: Job) -> list[str]:
        """Its evaluations so far, and where its traces are."""
        folder = self.folder(setup, job.label)
        evaluations = _evaluations(folder)
        curve = ", ".join(f"{e.decisions:,}: {e.total.rate:.1%}" for e in evaluations) or "none yet"
        traces = portable(folder / TRACES)
        return [
            f"evaluations (decisions: win rate): {curve}",
            f"traces: {traces} (uv run traces {traces}); probes over them: uv run probe <probe> {portable(folder)}",
        ]


def _evaluations(folder: Path) -> list[Evaluation]:
    """The run's evaluations, from its last checkpoint, or while it runs its latest evaluation's."""
    if (folder / LAST).exists():
        return runEvaluations(folder / LAST)
    saved = sorted((folder / EVALUATION_NETWORKS).glob("*.pt"), key=lambda path: int(path.stem))
    return runEvaluations(saved[-1]) if saved else []
