"""The league's training runs, several at a time (doc/rl-review.md R6.3).

A training run keeps only part of the machine busy: its env workers wait on the
learner's network between steps. The runs of one step of a generation (the two
mains; then the exploiters) don't depend on each other, so they train side by
side, each in its own worker process (which starts its own env workers).
"""

import logging
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed

import torch

from whitechapel.core.game import Game
from whitechapel.train.console import logToConsole
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.policy_maker import PolicyMaker
from whitechapel.train.league.policy_mix import PolicyMix
from whitechapel.train.league.run_job import RunJob
from whitechapel.train.train_result import TrainResult
from whitechapel.train.trainer import Trainer


def request(game: Game, job: RunJob, makePolicy: PolicyMaker) -> LeagueTrainRequest:
    """The trainer's request for a job of `game`: its opponents made into one mix."""
    side = job.config.side.opponent
    mix = PolicyMix([makePolicy(side, spec) for spec in job.opponentSpecs], list(job.weights))
    return LeagueTrainRequest(
        game=game,
        config=job.config,
        opponent=mix,
        runPrefix=job.runPrefix,
        checkpoints=job.checkpoints,
        generation=job.generation,
        role=job.role,
    )


def trainJob(game: Game, job: RunJob, trainer: Trainer[LeagueTrainRequest], makePolicy: PolicyMaker) -> TrainResult:
    return trainer(request(game, job, makePolicy))


def trainJobs(
    game: Game, jobs: list[RunJob], parallel: int, trainer: Trainer[LeagueTrainRequest], makePolicy: PolicyMaker
) -> Iterator[tuple[RunJob, TrainResult]]:
    """The runs, `parallel` at a time, each yielded as it finishes (so the league
    records it at once). If a run fails, the runs already training finish and
    are yielded, the ones not started yet are dropped, and then the failure is
    raised: a resumed league redoes only what didn't finish.

    Workers start with spawn (as the env and match workers do); each learner
    gets an equal share of the cores for PyTorch, and logs its lines with the
    run's name in front, since the runs share one console."""
    if parallel <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield job, trainJob(game, job, trainer, makePolicy)
        return
    workers = min(parallel, len(jobs))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker, initargs=(workers,)) as pool:
        futures: dict[Future[TrainResult], RunJob] = {
            pool.submit(_trainLogged, game, job, trainer, makePolicy): job for job in jobs
        }
        failure: BaseException | None = None
        for future in as_completed(futures):
            if future.cancelled():
                continue
            error = future.exception()
            if error is None:
                yield futures[future], future.result()
            elif failure is None:
                failure = error
                for other in futures:
                    other.cancel()  # those not started yet
        if failure is not None:
            raise failure


def _worker(workers: int):
    logToConsole()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))


def _trainLogged(game: Game, job: RunJob, trainer: Trainer[LeagueTrainRequest], makePolicy: PolicyMaker) -> TrainResult:
    tag = f"[g{job.generation} {job.config.side.value} {job.role.value}] "
    for handler in logging.getLogger().handlers:
        handler.setFormatter(logging.Formatter(tag + "%(message)s"))
    return trainJob(game, job, trainer, makePolicy)
