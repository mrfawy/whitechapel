"""What worked in a study (research/experiment_space.py), from its jobs'
configs and ratings alone, whatever the jobs are named: each job's method and
the ideas it added to the job it started from (or to its game's example
config), and each population's best agent, its network and how it was
trained, a step a job with its gain; and each done job's config as it ran."""

import copy
import tomllib
from typing import Any

import pytest
import tomli_w

from packages.research.tests.report_parts import measuredAt, promoted, savedAgent, solvedStudy
from packages.research.tests.study_parts import doneJob, runTable
from thoth.research.config_changes import changes
from thoth.research.job_recipe import JobRecipe
from thoth.research.job_types import JOB_TYPES
from thoth.research.models import JobKind
from thoth.research.study_report import StudyReport
from thoth.train import paths as trainPaths

LEAGUE = {
    "game": "toy",
    "name": "l1",
    "generations": 1,
    "main-exploiters": False,
    "runner": {"base": "new", "main-budget": 100, "exploiter-budget": 10},
    "chaser": {"base": "new", "main-budget": 50, "exploiter-budget": 10},
}


@pytest.fixture
def study(tmp_path):
    with solvedStudy(tmp_path) as studied:
        example = {key: value for key, value in runTable("").items() if key != "run-label"}  # runTable's, but its name
        (trainPaths.STUDY_SETTINGS / "toy" / "train.toml").write_text(tomli_w.dumps(example))
        yield studied


def wider(label: str) -> dict[str, Any]:
    table = runTable(label)
    table["runner"]["actor"]["hidden"] = 16
    return table


def startedFrom(study, parent: str, label: str, rate: float) -> dict[str, Any]:
    """A job that continues `parent`'s agent against it, at a smaller learning rate."""
    table: dict[str, Any] = {**copy.deepcopy(study.queue.job(parent).table), "run-label": label}
    agent = savedAgent(study, parent)
    table["runner"]["start"] = agent
    table["runner"]["ppo"]["learning-rate"] = 0.0001
    table["training-opponents"] = [f"{agent}:2", "random"]
    doneJob(study, table)
    measuredAt(study, label, rate)
    return table


def test_a_change_is_each_key_whose_value_differs_or_is_left_out_but_the_ignored():
    base = {"a": 1, "b": {"c_d": 2, "e": 3}, "f": 4}
    table = {"a": 1, "b": {"c-d": 5}, "f": 6, "g": 7}
    assert changes(base, table, {"f"}) == {"b.c-d": 5, "b.e": "(left out)", "g": 7}


def test_a_step_is_the_ideas_a_job_added_to_the_one_it_started_from(study):
    doneJob(study, runTable("base"))
    doneJob(study, wider("wider"))
    startedFrom(study, "wider", "child", 0.9)
    steps = StudyReport.of(study).space.steps
    assert steps["base"].ideas == {} and steps["base"].parent is None
    assert steps["wider"].ideas == {"runner.actor.hidden": "16"} and steps["wider"].parent is None
    assert steps["child"].ideas == {"runner.ppo.learning-rate": "0.0001"}  # not its start, nor its opponents
    assert steps["child"].parent == "wider" and steps["child"].method == "ppo"


def test_a_value_set_back_to_the_examples_is_no_idea(study):
    doneJob(study, wider("wider"))
    table = startedFrom(study, "wider", "child", 0.9)
    assert table["runner"]["actor"]["hidden"] == 16
    back: dict[str, Any] = {**copy.deepcopy(table), "run-label": "back"}
    back["runner"]["actor"]["hidden"] = 8  # the example's
    back["runner"]["start"] = savedAgent(study, "child")
    doneJob(study, back)
    assert StudyReport.of(study).space.steps["back"].ideas == {}


def test_the_best_agent_says_what_its_network_is_and_how_it_was_trained_a_step_a_job(study):
    doneJob(study, runTable("base"))
    doneJob(study, wider("wider"))
    doneJob(study, wider("other"))
    measuredAt(study, "base", 0.1)
    measuredAt(study, "wider", 0.5)
    measuredAt(study, "other", 0.6)
    startedFrom(study, "wider", "child", 0.95)
    promoted(study, "child", 0.95)  # the benchmark's best member
    lines = StudyReport.of(study).bestAgents().splitlines()
    assert lines[0].startswith("runner's best agent: #4 child, rating ") and lines[0].endswith(
        "worst match 95% vs random"
    )
    assert lines[1] == "  what it is: its network, mlp8"
    steps = [line.split() for line in lines[3:6]]
    assert [step[:3] for step in steps] == [
        ["baseline", "#1", "ppo"],
        ["1.", "#2", "ppo"],
        ["2.", "#4", "ppo"],
    ]  # not #3
    assert lines[4].endswith("runner.actor.hidden = 16") and "from scratch" in lines[4]
    assert lines[5].endswith("runner.ppo.learning-rate = 0.0001") and "from #2" in lines[5] and " +" in lines[5]
    assert lines[-1].endswith("report/configs/<job>.toml")


def test_a_gain_the_two_ratings_noise_covers_says_so(study):
    doneJob(study, runTable("base"))
    measuredAt(study, "base", 0.5)
    startedFrom(study, "base", "child", 0.52)
    promoted(study, "child", 0.52)
    step = next(line for line in StudyReport.of(study).bestAgents().splitlines() if line.strip().startswith("1."))
    assert "(within noise)" in step


def test_the_report_writes_each_done_jobs_config_as_it_ran(study):
    doneJob(study, runTable("base"))
    measuredAt(study, "base", 0.5)
    written = StudyReport.of(study).write()
    config = next(path for path in written if path.name == "base.toml")
    assert config.parent.name == "configs" and tomllib.loads(config.read_text()) == study.queue.job("base").table


def test_a_jobs_recipe_is_read_from_its_config_whatever_it_is_named(study):
    run = study.add(runTable("anything") | {"training-opponents": ["greedy:2", "random"]})
    league = study.add(LEAGUE)
    assert JOB_TYPES[JobKind.run].recipe(study.setup, run) == JobRecipe("ppo", ())
    assert JOB_TYPES[JobKind.league].recipe(study.setup, league) == JobRecipe("league", ())  # its bases are new
