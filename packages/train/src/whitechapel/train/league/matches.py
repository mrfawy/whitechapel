"""Evaluation matches: whole games between the game's two sides, on fixed seeds."""

import multiprocessing
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed

import torch

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy import Policy
from whitechapel.train.league.match_job import MatchJob
from whitechapel.train.tally import Tally


def matchSeed(firstId: int, secondId: int) -> int:
    """The first game's seed of a match between two league players: the same
    pairing always gets the same games. Note: pairs collide once a second-side
    id passes 1000 (~250 generations); changing the formula would change which
    games new pairs play, so it stays."""
    return 100_000 + 1_000 * firstId + secondId


def probeSeed(generation: int, opponentId: int) -> int:
    """The first game's seed of a main exploiter's probe or check against a
    league player: the same generation and opponent get the same games, apart
    from the table's matches."""
    return 50_000_000 + 10_000 * generation + opponentId


def benchmarkSeed(opponentId: int) -> int:
    """The first game's seed of a benchmark's match against a league player: the
    same opponent always gets the same games, apart from the table's and the probes'."""
    return 200_000_000 + opponentId


def play(game: Game, first: Policy, second: Policy, games: int, seed: int) -> Tally:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    if first.side != game.sides[0] or second.side != game.sides[1]:
        raise ValueError(
            f"a match is {game.sides[0].value} against {game.sides[1].value}, not {first} against {second}"
        )
    env = game.env(game.episodes[-1], first.reads | second.reads)
    tally = Tally()
    for g in range(games):
        playEpisode(env, {first.side: first, second.side: second}, seed + g)
        tally.add(env.infos[first.side][EPISODE_END])
    return tally


def playJob(game: Game, job: MatchJob) -> Tally:
    """One match, its policies made from the players' specs."""
    first, second = game.sides
    return play(
        game, makePolicy(game, first, job.firstSpec), makePolicy(game, second, job.secondSpec), job.games, job.seed
    )


def playJobs(game: Game, jobs: list[MatchJob], workers: int) -> Iterator[tuple[MatchJob, Tally]]:
    """The matches, `workers` at a time in worker processes, each yielded as it
    finishes (in any order). Games are the cost of a league round (about a
    minute each against a network that reads the belief), and the matches are
    independent, with fixed seeds, so they play in parallel with the same
    results as one by one. Workers start with spawn (as the training workers
    do) and run PyTorch on one thread each."""
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield job, playJob(game, job)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=_oneThread) as pool:
        futures: dict[Future[Tally], MatchJob] = {pool.submit(playJob, game, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            for future in futures:
                future.cancel()


def _oneThread():
    torch.set_num_threads(1)
