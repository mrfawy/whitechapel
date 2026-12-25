"""Evaluation matches: games between the game's two sides, on fixed seeds."""

import functools
from collections.abc import Iterator

from whitechapel.agents import makePolicy
from whitechapel.agents.paths import portable
from whitechapel.agents.spec import isCheckpoint
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy import Policy
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.recorder import Recorder
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.matches.played_match import PlayedMatch
from whitechapel.train.tally import Tally
from whitechapel.train.workers import inWorkers, oneThread


def play(game: Game, first: Policy, second: Policy, games: int, seed: int) -> Tally:
    """`games` whole games, seeds seed, seed+1, …; the same seeds give the same setups."""
    return _played(_env(game, (first, second), game.episodes[-1]), (first, second), games, seed)


def playJob(game: Game, job: MatchJob) -> PlayedMatch:
    """One match, its policies made from the players' specs, each game the
    job's episode; a traced job's games recorded as they pass (telemetry's
    Recorder only reads: they play the same), each game's players the job's specs."""
    first, second = game.sides
    players = (makePolicy(game, first, job.firstSpec), makePolicy(game, second, job.secondSpec))
    episode = job.episodeOf(game)
    env = _env(game, players, episode)
    if not job.traced:
        return PlayedMatch(_played(env, players, job.games, job.seed))
    specs = {first.value: _recorded(job.firstSpec), second.value: _recorded(job.secondSpec)}
    recorder = Recorder(env, game, episode, lambda: specs)
    return PlayedMatch(_played(recorder, players, job.games, job.seed), recorder.trace)


def playJobs(game: Game, jobs: list[MatchJob], workers: int) -> Iterator[tuple[MatchJob, PlayedMatch]]:
    """The matches, `workers` at a time in worker processes, each yielded as it
    finishes (in any order). Games are the cost of a league round (about a
    minute each against a network that reads the belief), and the matches are
    independent, with fixed seeds, so they play in parallel with the same
    results as one by one (train/workers.py). Each worker runs PyTorch on one thread."""
    yield from inWorkers(functools.partial(playJob, game), jobs, workers, oneThread)


def _env(game: Game, players: tuple[Policy, Policy], episode: str) -> TurnBasedEnv:
    """The env of `episode` of the game, running what both players read; ValueError for players not in the
    game's order."""
    first, second = players
    if first.side != game.sides[0] or second.side != game.sides[1]:
        raise ValueError(
            f"a match is {game.sides[0].value} against {game.sides[1].value}, not {first} against {second}"
        )
    return game.env(episode, first.reads | second.reads)


def _played(env: TurnBasedEnv | Recorder, players: tuple[Policy, Policy], games: int, seed: int) -> Tally:
    """The games played in `env` (the game's, or a recorder around it), counted."""
    first, second = players
    tally = Tally()
    for g in range(games):
        playEpisode(env, {first.side: first, second.side: second}, seed + g)
        tally.add(env.infos[first.side][EPISODE_END])
    return tally


def _recorded(spec: str) -> str:
    """A player's spec as a trace keeps it: a checkpoint relative to the root
    (so a trace copied to another machine replays there), a bot's name as it is."""
    return portable(spec) if isCheckpoint(spec) else spec
