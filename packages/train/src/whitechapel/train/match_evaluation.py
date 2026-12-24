"""A run's evaluation played as matches (an imitation's): a player, by spec,
against the run's eval opponents, the eval games shared among them by weight,
each opponent on fixed seeds of its own, so two players (a network and its
teacher, or a network after each round) play the same games. With the run's
telemetry on, the matches are traced (doc/telemetry.md)."""

import math
from collections.abc import Sequence

from whitechapel.core.game import Game
from whitechapel.train.evaluation_games import EvaluationGames
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.matches.played_match import PlayedMatch
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig

EVAL_SEED = 60_000_000  # the evaluation games' seeds, apart from the recorded games'
OPPONENT_SEEDS = 10_000  # each eval opponent's games on seeds of their own


def evaluationGames(game: Game, config: TrainConfig, player: str) -> EvaluationGames:
    """`player` playing the run's side against each of its eval opponents, in
    their order: each one's games, played in parallel (`config.envs` workers),
    and traced when the run's telemetry is on."""
    opponents = config.evaluated
    games = gameShares(config.evalGames, [opponent.weight for opponent in opponents])
    jobs: dict[MatchJob, int] = {}
    for index, (opponent, count) in enumerate(zip(opponents, games, strict=True)):
        if count > 0:
            specs = inOrder(config.side, game.sides[0], player, opponent.spec)
            seed = EVAL_SEED + OPPONENT_SEEDS * index
            jobs[MatchJob(*specs, count, seed, traced=config.telemetry)] = index
    played = {jobs[job]: match for job, match in matches.playJobs(game, list(jobs), config.envs)}
    return _evaluation(played, len(opponents))


def _evaluation(played: dict[int, PlayedMatch], opponents: int) -> EvaluationGames:
    """The matches by opponent index, in the opponents' order: an opponent
    given no games has an empty tally (and no trace)."""
    ordered = [played.get(index) for index in range(opponents)]
    tallies = [match.tally if match is not None else Tally() for match in ordered]
    traces = [match.trace for match in ordered if match is not None and match.trace is not None]
    return EvaluationGames(tallies, traces)


def gameShares(total: int, weights: Sequence[float]) -> list[int]:
    """`total` games shared by `weights`, in whole games (the largest remainders round up)."""
    whole = sum(weights)
    exact = [total * weight / whole for weight in weights]
    shares = [math.floor(value) for value in exact]
    byRemainder = sorted(range(len(exact)), key=lambda k: shares[k] - exact[k])
    for k in byRemainder[: total - sum(shares)]:
        shares[k] += 1
    return shares
