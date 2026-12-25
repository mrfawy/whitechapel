"""The outer loop (research/outer_loop.py, league_recipe.py), on fixed logs: a
league once a population goes the harness's attempts without progress, its
pick kept by the keep rule, and a promotion proposed, never written."""

import pytest

from packages.research.tests.study_parts import attempted, doneJob, scored, tictactoeStudy, toyStudy
from thoth.agents.paths import portable
from thoth.research.judge import Judge
from thoth.research.models import JobKind, JobState
from thoth.research.outer_loop import PROPOSAL, OuterLoop
from thoth.train import paths as trainPaths
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy_side import ToySide

CROSS = TicTacToeSide.cross


@pytest.fixture
def study(tmp_path):
    with tictactoeStudy(tmp_path) as opened:
        yield opened


def leagues(study) -> list:
    return [job for job in study.queue.jobs() if job.kind == JobKind.league]


def test_a_league_is_added_once_a_population_goes_the_harnesss_attempts_without_progress(study):
    ruler = study.setup.ruler(1)
    loop = OuterLoop(study, ruler)
    best = attempted(study, ruler, "first", 0.5, CROSS)
    attempted(study, ruler, "flat", 0.5, CROSS)
    assert loop.addLeagueIfDue() is None  # one attempt without progress: the harness waits for two
    attempted(study, ruler, "flatter", 0.49, CROSS)
    assert loop.addLeagueIfDue() == "league-1"
    (league,) = leagues(study)
    table = league.table
    assert (table["name"], table["generations"], table["train-eval"]) == ("league-1", 1, 4)
    assert table["cross"]["base"] == best.agent and table["cross"]["pool"] == ["random"]
    assert (table["cross"]["main-budget"], table["cross"]["exploiter-budget"]) == (256, 128)
    assert "budget" not in table["cross"]["ppo"] and table["cross"]["ppo"]["eval-every"] == 256  # the kept recipe's
    assert league.change == "the outer loop: cross not improved in 2 attempts"
    assert loop.addLeagueIfDue() is None  # one league at a time


def test_a_leagues_pick_is_kept_by_the_rule_and_restarts_the_count(study):
    ruler = study.setup.ruler(1)
    for label, rate in (("first", 0.5), ("flat", 0.5), ("flatter", 0.5)):
        attempted(study, ruler, label, rate, CROSS)
    label = OuterLoop(study, ruler).addLeagueIfDue()
    study.queue.claimed(label, "a test")
    study.queue.finish(label, 0)
    pick = study.setup.leaguesFolder / label / "deploy" / "cross.pt"
    pick.parent.mkdir(parents=True)
    pick.write_bytes(b"")  # a pick's file: its score is fixed below
    scored(ruler, portable(pick), CROSS, 0.7)
    (attempt,) = Judge(study, ruler).judged(study.queue.job(label))
    assert attempt.kept and attempt.agent == portable(pick) and study.log.sinceProgress("cross") == []
    attempted(study, ruler, "after", 0.69, CROSS)
    assert OuterLoop(study, ruler).addLeagueIfDue() is None and [job.state for job in leagues(study)] == [JobState.done]


def test_a_discarded_leagues_pick_restarts_the_count_too(study):
    ruler = study.setup.ruler(1)
    for label in ("first", "flat", "flatter"):
        attempted(study, ruler, label, 0.5, CROSS)
    label = OuterLoop(study, ruler).addLeagueIfDue()
    study.queue.claimed(label, "a test")
    study.queue.finish(label, 0)
    pick = study.setup.leaguesFolder / label / "deploy" / "cross.pt"
    pick.parent.mkdir(parents=True)
    pick.write_bytes(b"")
    scored(ruler, portable(pick), CROSS, 0.5)
    (attempt,) = Judge(study, ruler).judged(study.queue.job(label))
    assert not attempt.kept and study.log.sinceProgress("cross") == []


def test_no_league_starts_before_every_population_has_a_kept_best(tmp_path):
    with toyStudy(tmp_path) as toy:
        ruler = toy.setup.ruler(1)
        for label in ("first", "flat", "flatter"):
            attempted(toy, ruler, label, 0.5, ToySide.runner)
        assert OuterLoop(toy, ruler).stalePopulations() == ["runner"]
        assert OuterLoop(toy, ruler).addLeagueIfDue() is None and leagues(toy) == []


def test_a_promotion_is_proposed_once_the_kept_best_scores_above_the_harnesss_level_and_never_written(study):
    ruler = study.setup.ruler(1)
    scored(ruler, "random", CROSS, 0.5)  # the pool's member, as an agent
    first = attempted(study, ruler, "first", 0.6, CROSS)
    scored(ruler, first.agent, CROSS, 0.6, fresh=True)
    OuterLoop(study, ruler).afterJob()
    assert not (study.setup.folder / PROPOSAL).exists()
    strong = attempted(study, ruler, "strong", 0.9, CROSS)
    scored(ruler, strong.agent, CROSS, 0.88, fresh=True)
    OuterLoop(study, ruler).afterJob()
    proposal = (study.setup.folder / PROPOSAL).read_text()
    assert "cross: a promotion is due" in proposal and f"would add {strong.agent}" in proposal
    assert "would retire random" in proposal and "to approve it: benchmark --game tictactoe promote --add" in proposal
    assert not (trainPaths.BENCHMARKS / "tictactoe" / "v2.toml").exists()  # proposed, never written


def test_a_job_that_names_no_study_job_is_not_held_back(study):
    job = doneJob(study, {"game": "tictactoe", "name": "l", "generations": 1, "cross": {"base": "new"}})
    assert job.waitingFor == [] and job.state == JobState.done
