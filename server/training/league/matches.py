"""Evaluation matches: whole games between a Jack and a police policy, on fixed seeds."""

import multiprocessing
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed

import torch

from agents import makePolicy
from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import Policy
from rl.side import Side
from rl.whole_game import playWholeGame
from training.league.match_job import MatchJob
from training.league.match_result import MatchResult


def matchSeed(jackId: int, policeId: int) -> int:
    """The first game's seed of a match between two league players: the same
    pairing always gets the same games. Note: pairs collide once a police id
    passes 1000 (~250 generations); changing the formula would change which
    games new pairs play, so it stays."""
    return 100_000 + 1_000 * jackId + policeId


def probeSeed(generation: int, opponentId: int) -> int:
    """The first game's seed of a main exploiter's probe or check against a
    league player: the same generation and opponent get the same games, apart
    from the table's matches."""
    return 50_000_000 + 10_000 * generation + opponentId


def play(jack: Policy, police: Policy, games: int, seed: int) -> MatchResult:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    if jack.side != Side.jack or police.side != Side.police:
        raise ValueError(f"a match is a Jack against the police, not {jack} against {police}")
    env = WhitechapelEnv(policeBelief=police.readsBelief)
    wins = arrests = 0
    for g in range(games):
        game = playWholeGame(env, jack, police, seed + g)
        wins += game.outcome.jackWon
        arrests += game.outcome == Outcome.JACK_ARRESTED
    return MatchResult(games, wins, arrests)


def playJob(job: MatchJob) -> MatchResult:
    """One match, its policies made from the players' specs."""
    return play(makePolicy(Side.jack, job.jackSpec), makePolicy(Side.police, job.policeSpec), job.games, job.seed)


def playJobs(jobs: list[MatchJob], workers: int) -> Iterator[tuple[MatchJob, MatchResult]]:
    """The matches, `workers` at a time in worker processes, each yielded as it
    finishes (in any order). Games are the cost of a league round (about a
    minute each against a network that reads the belief), and the matches are
    independent, with fixed seeds, so they play in parallel with the same
    results as one by one. Workers start with spawn (as the training workers
    do) and run PyTorch on one thread each."""
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield job, playJob(job)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=_oneThread) as pool:
        futures: dict[Future[MatchResult], MatchJob] = {pool.submit(playJob, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            for future in futures:
                future.cancel()


def _oneThread():
    torch.set_num_threads(1)
