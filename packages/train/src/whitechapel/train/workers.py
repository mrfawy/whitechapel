"""One pool of worker processes for the trainer's independent jobs: matches and training runs."""

import multiprocessing
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from typing import TypeVar

import torch

J = TypeVar("J")  # a job
R = TypeVar("R")  # its result


def inWorkers(
    work: Callable[[J], R], jobs: list[J], workers: int, initializer: Callable[[], None]
) -> Iterator[tuple[J, R]]:
    """Each job's result as it finishes (in any order), `workers` at a time in
    spawned worker processes (each started by `initializer`), or in this process
    with one worker or one job. If a job fails, the jobs already running finish
    and are yielded, those not started are dropped, and then the failure is
    raised: a caller recording each result redoes only what didn't finish."""
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield job, work(job)
        return
    yield from _inPool(work, jobs, workers, initializer)


def _inPool(
    work: Callable[[J], R], jobs: list[J], workers: int, initializer: Callable[[], None]
) -> Iterator[tuple[J, R]]:
    """inWorkers in spawned worker processes."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=initializer) as pool:
        futures: dict[Future[R], J] = {pool.submit(work, job): job for job in jobs}
        failure: BaseException | None = None
        for future in as_completed(futures):
            if future.cancelled():
                continue
            error = future.exception()
            if error is None:
                yield futures[future], future.result()
            elif failure is None:
                failure = error
                _cancelAll(futures)  # those not started yet
        if failure is not None:
            raise failure


def _cancelAll(futures: Iterable[Future]) -> None:
    for future in futures:
        future.cancel()


def oneThread() -> None:
    """A worker's start: PyTorch on one thread, as each worker has one core."""
    torch.set_num_threads(1)
