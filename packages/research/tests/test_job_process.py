"""A job's process (research/job_process.py): it lays the study's constraints
over its job's config as they are when it starts, records the config it runs
with, and fails a job they make wrong before it trains."""

import pytest

from packages.research.tests.study_parts import runTable, toyStudy, writeConstraints
from thoth.research.job_process import execute
from toychase.toy import GAME


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_a_job_the_constraints_make_wrong_fails_in_its_process_before_it_trains(study):
    study.add(runTable("a", extra={"training-opponents": ["greedy"]}))
    writeConstraints(GAME, train='opponent = "random"\n')  # written after it was added: the job can't have both
    study.queue.claimed("a", "a test")
    with pytest.raises(ValueError, match="^under the study's constraints: "):
        execute(study, study.queue.job("a"))
    assert not (study.setup.runsFolder / "a").exists()


def test_a_job_runs_with_the_constraints_as_they_are_when_its_process_starts_and_records_them(study):
    study.add(runTable("a"))
    writeConstraints(GAME, train="eval-games = 2\n")  # written after it was added
    study.queue.claimed("a", "a test")
    execute(study, study.queue.job("a"))
    assert study.queue.job("a").table["eval-games"] == 2
