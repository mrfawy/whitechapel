"""A league job (research/league_job_type.py): once it ends, it counts the
decisions its runs trained, as their last checkpoints record them, not the
budget it declared."""

import pytest

from packages.research.tests.study_parts import toyStudy
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.research.job_types import JOB_TYPES
from thoth.research.models import JobKind
from thoth.train import paths
from thoth.train.league.finished_run import FinishedRun
from thoth.train.league.learner_slot import LearnerSlot
from thoth.train.league.models import Role
from thoth.train.league.registry import Registry
from toychase.toy import GAME
from toychase.toy_side import ToySide

LEAGUE = {
    "game": "toy",
    "name": "l1",
    "runner": {"base": "new", "main-budget": 100_000, "exploiter-budget": 100_000},
    "chaser": {"base": "new", "main-budget": 100_000, "exploiter-budget": 100_000},
}


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_a_league_job_counts_the_decisions_its_runs_trained(study):
    job = study.add(LEAGUE)
    folder = study.setup.leaguesFolder / "l1"
    with Registry(paths.registryPath(folder)) as registry:
        generation = registry.generations.open()
        for side, trained in ((ToySide.runner, 1_234), (ToySide.chaser, 567)):
            path = folder / "runs" / side.value / "last.pt"
            Checkpoint.new(GAME, side, NetworkSpec.of("mlp", hidden=8), {"decisions": trained}).save(path)
            run = registry.generations.startRun(LearnerSlot(generation.id, side, Role.main), None, "new")
            registry.generations.finishRun(run.id, FinishedRun(f"run-{side.value}", str(path), 0.5, 0.5))
    assert JOB_TYPES[JobKind.league].decisions(study.setup, job) == 1_234 + 567  # not its 400,000 a generation
