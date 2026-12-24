"""Training runs, several at a time.

A training run keeps only part of the machine busy: its env workers wait on the
learner's network between steps. Runs that don't depend on each other (a
league's two mains, then its exploiters; a network or shaper selection's
candidates)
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
from whitechapel.train.run_job import RunJob
from whitechapel.train.train_result import TrainResult
from whitechapel.train.trainer import Trainer
from whitechapel.train.workers import inWorkers

JobT = TypeVar("JobT", bound=RunJob)  # a kind of run job (a league's has more on it)


def trainJob(game: Game, job: RunJob, trainer: Trainer) -> TrainResult:
    """The job trained: the trainer makes its opponents from their specs, in this process."""
    return trainer(job.request(game))


def trainJobs(game: Game, jobs: list[JobT], parallel: int, trainer: Trainer) -> Iterator[tuple[JobT, TrainResult]]:
    """The runs, `parallel` at a time, each yielded as it finishes (so the caller
    records it at once); on a failure, as train/workers.py says. Each learner
    gets an equal share of the cores for PyTorch, and logs its lines with its
    job's tag in front, since the runs share one console."""
    workers = min(parallel, len(jobs))
    if workers <= 1:  # in this process, on its own console
        for job in jobs:
            yield job, trainJob(game, job, trainer)
        return
    work = functools.partial(_trainLogged, game, trainer=trainer)
    yield from inWorkers(work, jobs, workers, functools.partial(_worker, workers))


def _worker(workers: int) -> None:
    logToConsole()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))


def _trainLogged(game: Game, job: RunJob, *, trainer: Trainer) -> TrainResult:
    for handler in logging.getLogger().handlers:
        handler.setFormatter(logging.Formatter(job.tag + "%(message)s"))
    return trainJob(game, job, trainer)
