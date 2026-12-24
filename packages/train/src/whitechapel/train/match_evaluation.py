"""A run's evaluation played as matches (an imitation's): a player, by spec,
against the run's eval opponents, the eval games shared among them by weight,
each opponent on fixed seeds of its own, so two players (a network and its
teacher, or a network after each round) play the same games."""

import math
from collections.abc import Sequence

from whitechapel.core.game import Game
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig

EVAL_SEED = 60_000_000  # the evaluation games' seeds, apart from the recorded games'
OPPONENT_SEEDS = 10_000  # each eval opponent's games on seeds of their own


def matchTallies(game: Game, config: TrainConfig, player: str) -> list[Tally]:
    """`player` playing the run's side against each of its eval opponents, in
    their order: each one's games, played in parallel (`config.envs` workers)."""
    opponents = config.evaluated
    games = gameShares(config.evalGames, [opponent.weight for opponent in opponents])
    jobs: dict[MatchJob, int] = {}
    for index, (opponent, count) in enumerate(zip(opponents, games, strict=True)):
        if count > 0:
            specs = inOrder(config.side, game.sides[0], player, opponent.spec)
            jobs[MatchJob(*specs, count, EVAL_SEED + OPPONENT_SEEDS * index)] = index
    tallies = [Tally() for _ in opponents]
    for job, tally in matches.playJobs(game, list(jobs), config.envs):
        tallies[jobs[job]] = tally
    return tallies


def gameShares(total: int, weights: Sequence[float]) -> list[int]:
    """`total` games shared by `weights`, in whole games (the largest remainders round up)."""
    whole = sum(weights)
    exact = [total * weight / whole for weight in weights]
    shares = [math.floor(value) for value in exact]
    byRemainder = sorted(range(len(exact)), key=lambda k: shares[k] - exact[k])
    for k in byRemainder[: total - sum(shares)]:
        shares[k] += 1
    return shares
