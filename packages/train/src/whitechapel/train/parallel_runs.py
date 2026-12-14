"""Training runs, several at a time.

A training run keeps only part of the machine busy: its env workers wait on the
learner's network between steps. Runs that don't depend on each other (a
league's two mains, then its exploiters; a network selection's candidates)
train side by side, each in its own worker process (which starts its own env
workers): train/workers.py."""

import functools
import logging
import os
from collections.abc import Iterator
from typing import TypeVar

import torch

from whitechapel.core.game import Game
from whitechapel.train.console import logToConsole
from whitechapel.train.policy_maker import PolicyMaker
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult
from whitechapel.train.trainer import Trainer
from whitechapel.train.workers import inWorkers

JobT = TypeVar("JobT", bound=RunJob)  # a kind of run job (a league's has more on it)


def request(game: Game, job: RunJob, makePolicy: PolicyMaker) -> TrainRequest:
    """The trainer's request for a job of `game`: its opponents made into one mix."""
    side = job.config.side.opponent
    mix = PolicyMix([makePolicy(side, spec) for spec in job.opponentSpecs], list(job.weights))
    return job.request(game, mix)


def trainJob(game: Game, job: RunJob, trainer: Trainer, makePolicy: PolicyMaker) -> TrainResult:
    return trainer(request(game, job, makePolicy))


def trainJobs(
    game: Game, jobs: list[JobT], parallel: int, trainer: Trainer, makePolicy: PolicyMaker
) -> Iterator[tuple[JobT, TrainResult]]:
    """The runs, `parallel` at a time, each yielded as it finishes (so the caller
    records it at once); on a failure, as train/workers.py says. Each learner
    gets an equal share of the cores for PyTorch, and logs its lines with its
    job's tag in front, since the runs share one console."""
    workers = min(parallel, len(jobs))
    if workers <= 1:  # in this process, on its own console
        for job in jobs:
            yield job, trainJob(game, job, trainer, makePolicy)
        return
    work = functools.partial(_trainLogged, game, trainer=trainer, makePolicy=makePolicy)
    yield from inWorkers(work, jobs, workers, functools.partial(_worker, workers))


def _worker(workers: int) -> None:
    logToConsole()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))


def _trainLogged(game: Game, job: RunJob, *, trainer: Trainer, makePolicy: PolicyMaker) -> TrainResult:
    for handler in logging.getLogger().handlers:
        handler.setFormatter(logging.Formatter(job.tag + "%(message)s"))
    return trainJob(game, job, trainer, makePolicy)
