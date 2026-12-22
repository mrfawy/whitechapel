"""Training runs side by side (train/parallel_runs.py), in worker processes."""

import time
from pathlib import Path

import pytest

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import GAME, newLeague
from whitechapel.core.policy_registry import POLICIES
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import parallel_runs
from whitechapel.train.league.league_run_job import LeagueRunJob
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.models import Role
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult


def records(tmp_path: Path, parallelRuns: int) -> dict:
    """What a scripted league records over a generation, trained `parallelRuns` at a time."""
    lg = newLeague(tmp_path, trainer=FakeTrainer(tmp_path / "runs", rate=0.6), parallelRuns=parallelRuns)
    lg.run(generations=1)  # the mains side by side, then the four exploiters
    r = lg.registry
    responses = r.generations.responses()
    seen = {
        "runs": [(x.generationId, x.population, x.role, x.run, x.lastRate, Path(x.init).name) for x in responses],
        "verdicts": [(v.joins, v.resets) if (v := r.generations.verdict(x.id)) else None for x in responses],
        "players": [(p.population, p.name, p.role, p.active) for p in r.players.all(activeOnly=False)],
        "value": [g.value for g in r.generations.all()],
    }
    r.close()
    return seen


def test_runs_side_by_side_record_the_same_league_as_one_at_a_time(tmp_path):
    together = records(tmp_path / "together", parallelRuns=2)
    assert together == records(tmp_path / "alone", parallelRuns=1)
    assert {role for _, _, role, *_ in together["runs"]} == set(Role)


def slowOrCrashing(request: LeagueTrainRequest) -> TrainResult:
    """A league exploiter's run crashes at once; any other run takes a second."""
    if request.role == Role.leagueExploiter:
        raise RuntimeError("training crashed")
    time.sleep(1.0)
    path = Path(request.config.init or "") / "last.pt"
    return TrainResult(request.runPrefix, best=path, last=path, bestRate=0.5, randomRate=0.1, passAt=0.0, lastRate=0.5)


def job(responseId: int, role: Role, tmp_path: Path) -> LeagueRunJob:
    config = TrainConfig(population=RUNNERS, init=str(tmp_path))
    return LeagueRunJob(config, ("random",), (1.0,), f"run-{responseId}", tmp_path / "runs", responseId, 1, role)


def test_a_crashed_run_lets_the_run_beside_it_finish_then_is_raised(tmp_path):
    jobs = [job(1, Role.leagueExploiter, tmp_path), job(2, Role.exploiter, tmp_path)]
    finished = []
    with pytest.raises(RuntimeError, match="training crashed"):
        for done, result in parallel_runs.trainJobs(GAME, jobs, 2, slowOrCrashing, POLICIES.make):
            finished.append((done.responseId, result.run))
    assert finished == [(2, "run-2")]  # recorded, so a resumed league doesn't train it again


def test_a_job_becomes_the_trainers_request_with_its_opponents_mixed():
    config = TrainConfig(population=CHASERS, init="base.pt")
    job = LeagueRunJob(config, ("greedy", "random"), (0.75, 0.25), "p", Path("league/runs"), 7, 3, Role.main)
    request = parallel_runs.request(GAME, job, POLICIES.make)
    assert request.game is GAME and isinstance(request, LeagueTrainRequest)  # a league's job asks as a league's run
    assert (request.config, request.runPrefix, request.generation, request.role) == (config, "p", 3, Role.main)
    plain = RunJob(config, ("greedy",), (1.0,), "p", Path("selection/runs"))
    assert type(parallel_runs.request(GAME, plain, POLICIES.make)) is TrainRequest
    assert request.checkpoints == Path("league/runs")
    mix = request.opponents
    assert isinstance(mix, PolicyMix)
    assert list(mix.members) == [ToySide.runner]  # the chasers' opponents: the runners' seat
    assert [m.side for m in mix.members[ToySide.runner]] == [ToySide.runner, ToySide.runner]
    assert mix.weights == pytest.approx([0.75, 0.25])
