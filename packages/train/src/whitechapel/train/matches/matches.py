"""Evaluation matches: whole games between the game's two sides, on fixed seeds."""

import functools
from collections.abc import Iterator

import torch

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy import Policy
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.tally import Tally
from whitechapel.train.workers import inWorkers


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
    results as one by one (train/workers.py). Each worker runs PyTorch on one thread."""
    yield from inWorkers(functools.partial(playJob, game), jobs, workers, _oneThread)


def _oneThread():
    torch.set_num_threads(1)
