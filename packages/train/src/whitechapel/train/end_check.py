"""A training run's end check (make train): the network the run started from
(start.pt) and the one it ended with (last.pt) play the same whole games against
its training opponents and against each opponent of a fixed pool, and the run's
summary.txt says against which the end network is better or worse beyond noise.

A rate against the training pool is the shares times the rates against its
members, each member a match of its own, with the variance
sum(share² p(1-p) / games), as the league rates a player against a mix. The end
network is better beyond noise when its rate exceeds the start network's by more
than 2 standard errors of the difference (2 √(start's variance + end's)), worse
beyond noise when it falls short by as much, and level otherwise."""

import math
from collections.abc import Sequence

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.league.match_job import MatchJob
from whitechapel.train.league.matches import playJobs
from whitechapel.train.opponent_pool import OpponentPool, shortName
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_result import TrainResult

CHECK_SEED = 300_000  # the first opponent's first game; the next opponent's games start 1000 seeds on
BETTER, WORSE, LEVEL = "better beyond noise", "worse beyond noise", "level"


def endCheck(
    game: Game, config: TrainConfig, training: OpponentPool, fixedPool: Sequence[str], result: TrainResult
) -> str:
    """The run's summary: what it trained, its curve, and the end check's table and verdict."""
    if result.start is None:
        raise ValueError(f"run {result.run} saved no start.pt to check against")
    side, games = config.side, config.evalEpisodes
    pools = [("training opponents", training)] + [(shortName(spec), OpponentPool.of([spec])) for spec in fixedPool]
    networks = (str(result.start), str(result.last))
    tallies = play(game, side, networks, [spec for _, pool in pools for spec in pool.specs], games, config.envs)
    width = max(len(name) for name, _ in pools) + 2
    rows = []
    for name, pool in pools:
        (startRate, startVariance), (endRate, endVariance) = (
            rateAgainst({spec: tallies[network, spec] for spec in pool.specs}, pool, config.metric, side)
            for network in networks
        )
        rows.append((name, startRate, endRate, verdictOf(endRate - startRate, startVariance + endVariance)))
    worse = [name for name, *_, verdict in rows[1:] if verdict == WORSE]
    forgot = f"worse beyond noise against {', '.join(worse)}" if worse else "no fixed-pool opponent worse beyond noise"
    return "\n".join(
        [
            f"run {result.run}: {side.value} against {training.describe()}, from {config.init or 'a new network'}",
            curveLine(result, games),
            f"end check, {games} whole games per opponent, the same games for the start network and the end one "
            f"({side.value}'s {config.metric} rate):",
            f"  {'':<{width}}start    end",
            *(f"  {name:<{width}}{start:>5.0%}  {end:>5.0%}   {verdict}" for name, start, end, verdict in rows),
            f"verdict: {'better' if rows[0][3] == BETTER else 'not better'} against its training opponents "
            f"beyond noise; {forgot}",
        ]
    )


def play(
    game: Game, side: Side, networks: Sequence[str], opponents: Sequence[str], games: int, workers: int
) -> dict[tuple[str, str], Tally]:
    """Every network against every opponent, `games` games each; an opponent's
    games have the same seeds for every network."""
    seeds = {spec: CHECK_SEED + 1_000 * i for i, spec in enumerate(dict.fromkeys(opponents))}
    first = side == game.sides[0]
    jobs = [
        MatchJob(network if first else spec, spec if first else network, games, seed)
        for network in networks
        for spec, seed in seeds.items()
    ]
    return {
        (job.firstSpec, job.secondSpec) if first else (job.secondSpec, job.firstSpec): tally
        for job, tally in playJobs(game, jobs, workers)
    }


def rateAgainst(tallies: dict[str, Tally], pool: OpponentPool, metric: str, side: Side) -> tuple[float, float]:
    """The rate against the pool (its shares times the rate against each member) and its variance."""
    rates = [(share, tallies[spec].rate(metric, side), tallies[spec].games) for spec, share in pool.shares()]
    rate = sum(share * p for share, p, _ in rates)
    variance = sum(share**2 * p * (1 - p) / games for share, p, games in rates if games)
    return rate, variance


def verdictOf(gain: float, variance: float) -> str:
    noise = 2 * math.sqrt(variance)
    return BETTER if gain > noise else WORSE if gain < -noise else LEVEL


def curveLine(result: TrainResult, games: int) -> str:
    """The run's evaluations against its training opponents, during training."""
    if not result.curve:
        return "training curve: no evaluation"
    decisions, best = max(result.curve, key=lambda point: point[1])
    return (
        f"training curve, {games} games an evaluation: {result.curve[0][1]:.0%} at the start, "
        f"best {best:.0%} at {decisions} decisions, last {result.curve[-1][1]:.0%} at {result.curve[-1][0]} decisions"
    )
