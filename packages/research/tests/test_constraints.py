"""A study's constraints (research/constraints.py, job_types.py): one file
per kind of job, each a partial config of its kind that always wins, empty
by default; checked as it loads; laid over a job of its kind as the job
starts, which records the config it ran with."""

import pytest

from packages.research.tests.study_parts import runTable, toyStudy, writeConstraints
from thoth.core.testing.present import present
from thoth.research.job_listing import jobShown
from thoth.research.job_types import constraintsOf
from thoth.research.models import JobKind
from toychase.toy import GAME

BUDGET_CONSTRAINT = "[runner.ppo]\nbudget = 256\n"
LEAGUE = {
    "game": "toy",
    "name": "l1",
    "generations": 3,
    "main-exploiters": False,
    "runner": {"base": "new", "main-budget": 100, "exploiter-budget": 10},
    "chaser": {"base": "new", "main-budget": 50, "exploiter-budget": 10},
}


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_constraints_that_set_nothing_force_nothing():
    writeConstraints(GAME)
    assert constraintsOf(GAME, JobKind.run).overlaid(runTable("a"), 0) == runTable("a")
    assert constraintsOf(GAME, JobKind.league).overlaid(LEAGUE, 0) == LEAGUE


def test_a_key_the_constraints_set_wins_over_the_jobs_and_the_rest_stays():
    writeConstraints(GAME, "eval-games = 8\n[runner.ppo]\nbudget = 256\n[chaser.ppo]\nbudget = 128\n")
    job = runTable("a")
    job["eval_games"] = job.pop("eval-games")  # a key spelled with _ or -, alike
    table = constraintsOf(GAME, JobKind.run).overlaid(job, 0)
    assert table["eval-games"] == 8 and "eval_games" not in table
    assert table["runner"]["ppo"] == runTable("a")["runner"]["ppo"] | {"budget": 256}
    assert table["runner"]["actor"] == runTable("a")["runner"]["actor"] and table["chaser"] == {"ppo": {"budget": 128}}


def test_each_kind_of_job_has_its_own_constraints_and_a_key_its_config_hasnt_got_is_refused_as_they_load():
    writeConstraints(GAME, train="[runner.ppo]\nbudgte = 256\n")
    with pytest.raises(ValueError, match="train_constraints.toml: no such key: runner-ppo-budgte"):
        constraintsOf(GAME, JobKind.run)
    writeConstraints(GAME, league=BUDGET_CONSTRAINT)  # a run config's key, not a league's
    with pytest.raises(ValueError, match="league_constraints.toml: no such key: runner-ppo-budget"):
        constraintsOf(GAME, JobKind.league)


def test_a_job_declares_the_cost_the_constraints_of_its_kind_give_it(study):
    writeConstraints(GAME, train=BUDGET_CONSTRAINT, league="[runner]\nmain-budget = 200\n")
    assert study.add(runTable("a")).cost == 256  # its own config says 512
    assert study.add(LEAGUE).cost == 3 * (200 + 10 + 50 + 10)  # its own config says 100


def test_a_started_job_records_the_overlaid_config_it_runs_with(study):
    study.add(runTable("a"))
    writeConstraints(GAME, train=BUDGET_CONSTRAINT)  # changed after it was added: it starts under them as they are
    started = study.start(present(study.queue.claim("runner")))
    assert started.table["runner"]["ppo"]["budget"] == 256 and started.cost == 256
    shown = jobShown(study, started)
    assert "its config, as it ran:" in shown and '"budget": 256' in shown


GROWING = "[runner.ppo]\nbudget = { start = 256, growth = 2.0, cap = 1_024 }\n"


def test_a_growing_constraint_is_laid_over_at_the_level_given():
    writeConstraints(GAME, GROWING)
    budgets = [
        constraintsOf(GAME, JobKind.run).overlaid(runTable("a"), level)["runner"]["ppo"]["budget"] for level in range(4)
    ]
    assert budgets == [256, 512, 1_024, 1_024]


def test_a_growing_constraint_written_wrong_is_refused_as_they_load():
    writeConstraints(GAME, "[runner.ppo]\nbudget = { start = 256, growth = 2.0 }\n")
    with pytest.raises(ValueError, match=r"train_constraints.toml: a growing value is \{ start, growth, cap \}"):
        constraintsOf(GAME, JobKind.run)


def test_the_constraints_list_their_growing_values_by_key():
    writeConstraints(GAME, GROWING + "patience = 3\n")
    ((key, growth),) = constraintsOf(GAME, JobKind.run).growths()
    assert key == "runner.ppo.budget" and growth.at(1) == 512


def test_a_job_runs_with_the_budget_of_the_level_the_study_is_on_as_it_starts(tmp_path):
    levels = [0]
    with toyStudy(tmp_path, lambda: levels[0]) as study:
        writeConstraints(GAME, GROWING)  # the toy study is made with none
        assert study.add(runTable("a")).cost == 256  # added at level 0
        levels[0] = 2  # two promotions before it starts
        started = study.start(present(study.queue.claim("a-runner")))
        assert started.cost == 1_024 and started.table["runner"]["ppo"]["budget"] == 1_024
