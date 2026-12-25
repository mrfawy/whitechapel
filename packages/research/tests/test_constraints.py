"""A study's constraints (research/constraints.py): a partial run config
that always wins, empty by default; checked as it loads; laid over a run
job's config as the job starts, which records the config it ran with and the
fingerprint of the file it ran under."""

import pytest

from packages.research.tests.study_parts import runTable, toyStudy, writeConstraints
from thoth.core.testing.present import present
from thoth.research.constraints import Constraints
from thoth.research.job_listing import jobShown
from toychase.toy import GAME

BUDGET_CONSTRAINT = "[runner.ppo]\nbudget = 256\n"


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_constraints_that_set_nothing_force_nothing():
    writeConstraints(GAME)
    constraints = Constraints.forGame(GAME)
    assert constraints.run == {} and constraints.overlaid(runTable("a")) == runTable("a")


def test_a_key_the_constraints_set_wins_over_the_jobs_and_the_rest_stays():
    writeConstraints(GAME, "eval-games = 8\n[runner.ppo]\nbudget = 256\n[chaser.ppo]\nbudget = 128\n")
    job = runTable("a")
    job["eval_games"] = job.pop("eval-games")  # a key spelled with _ or -, alike
    table = Constraints.forGame(GAME).overlaid(job)
    assert table["eval-games"] == 8 and "eval_games" not in table
    assert table["runner"]["ppo"] == runTable("a")["runner"]["ppo"] | {"budget": 256}
    assert table["runner"]["actor"] == runTable("a")["runner"]["actor"] and table["chaser"] == {"ppo": {"budget": 128}}


def test_constraints_with_a_key_no_run_config_has_are_refused_as_they_load():
    writeConstraints(GAME, "[runner.ppo]\nbudgte = 256\n")
    with pytest.raises(ValueError, match="no such key: runner-ppo-budgte"):
        Constraints.forGame(GAME)


def test_a_job_declares_the_cost_the_constraints_give_it(study):
    writeConstraints(GAME, BUDGET_CONSTRAINT)
    assert study.add(runTable("a")).cost == 256  # its own config says 512


def test_a_started_job_records_the_overlaid_config_it_runs_with_and_the_constraints_fingerprint(study):
    study.add(runTable("a"))
    writeConstraints(GAME, BUDGET_CONSTRAINT)  # changed after it was added: it starts under them as they are
    started = study.start(present(study.queue.claim("runner")))
    assert started.table["runner"]["ppo"]["budget"] == 256 and started.cost == 256
    assert started.constraints == Constraints.forGame(GAME).fingerprint
    shown = jobShown(study, study.setup.ruler(1), started)
    assert f"its config, as it ran (constraints {started.constraints}):" in shown and '"budget": 256' in shown


def test_the_fingerprint_changes_with_the_file():
    writeConstraints(GAME)
    empty = Constraints.forGame(GAME).fingerprint
    writeConstraints(GAME, BUDGET_CONSTRAINT)
    assert Constraints.forGame(GAME).fingerprint != empty
    writeConstraints(GAME)
    assert Constraints.forGame(GAME).fingerprint == empty
