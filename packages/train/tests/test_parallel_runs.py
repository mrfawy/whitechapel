"""Training runs side by side (train/parallel_runs.py), in worker processes."""

import time
from pathlib import Path

import pytest

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import GAME, newLeague
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import parallel_runs
from whitechapel.train.league.league_run_job import LeagueRunJob
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.models import Role
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult
from whitechapel.train.weighted_opponent import WeightedOpponent


def records(tmp_path: Path, parallelRuns: int) -> dict:
    """What a scripted league records over a generation, trained `parallelRuns` at a time."""
    lg = newLeague(tmp_path, trainer=FakeTrainer(tmp_path / "runs", rate=0.6), parallelRuns=parallelRuns)
    lg.run(generations=1)  # the mains side by side, then the four exploiters
    r = lg.registry
    responses = r.generations.responses()
    seen = {
        "runs": [(x.generationId, x.side, x.role, x.run, x.lastRate, Path(x.init).name) for x in responses],
        "verdicts": [(v.joins, v.resets) if (v := r.generations.verdict(x.id)) else None for x in responses],
        "players": [(p.side, p.name, p.role, p.active) for p in r.population.players(activeOnly=False)],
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
    return TrainResult(
        request.config.runLabel, best=path, last=path, bestRate=0.5, randomRate=0.1, passAt=0.0, lastRate=0.5
    )


def job(responseId: int, role: Role, tmp_path: Path) -> LeagueRunJob:
    config = TrainConfig(side=ToySide.runner, init=str(tmp_path), runLabel=f"run-{responseId}")
    return LeagueRunJob(config, tmp_path / "runs", responseId, 1, role)


def test_a_crashed_run_lets_the_run_beside_it_finish_then_is_raised(tmp_path):
    jobs = [job(1, Role.leagueExploiter, tmp_path), job(2, Role.exploiter, tmp_path)]
    finished = []
    with pytest.raises(RuntimeError, match="training crashed"):
        for done, result in parallel_runs.trainJobs(GAME, jobs, 2, slowOrCrashing):
            finished.append((done.responseId, result.run))
    assert finished == [(2, "run-2")]  # recorded, so a resumed league doesn't train it again


def test_a_job_becomes_the_trainers_request_with_its_run_definition():
    opponents = (WeightedOpponent("greedy", 0.75), WeightedOpponent("random", 0.25))
    config = TrainConfig(side=ToySide.chaser, init="base.pt", trainingOpponents=opponents, runLabel="p")
    request = LeagueRunJob(config, Path("league/runs"), 7, 3, Role.main).request(GAME)
    assert request.game is GAME and isinstance(request, LeagueTrainRequest)  # a league's job asks as a league's run
    assert (request.config, request.generation, request.role) == (config, 3, Role.main)
    assert request.checkpoints == Path("league/runs") and request.config.trainingOpponents == opponents
    assert type(RunJob(config, Path("selection/runs")).request(GAME)) is TrainRequest
