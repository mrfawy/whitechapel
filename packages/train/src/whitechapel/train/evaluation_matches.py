"""A run's evaluation games, played as matches (train/matches/), whatever its
objective: a player, by spec, against each of the run's eval opponents, the
eval games shared among them by weight in whole games, each opponent's on seeds
drawn from the run's seed and the opponent's place, each game the run's
episode, split among the run's evaluation workers. Any two players of a run (its network after each evaluation, its
random baseline, an imitation's teacher), and any two runs of one seed (a
selection's candidates), play the same games."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from whitechapel.core.game import Game
from whitechapel.core.turn_based_env import SEEDS
from whitechapel.train.evaluation_games import EvaluationGames
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.played_match import PlayedMatch
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig

Chunk = tuple[int, int]  # a match's place in an evaluation: its eval opponent's, then its own among that one's


@dataclass(frozen=True)
class EvaluationMatches:
    """The evaluation games of the run `config` describes, of `game`, each one
    `episode` (the run's), played by `playMatches` (the matches' playJobs, or a
    stand-in in tests) in the run's evaluation workers. Each eval opponent's
    games are split into as many matches as there are workers (fewer when it
    has fewer games), near-equal runs of consecutive games, so every worker
    plays even against one opponent; game g of an opponent is always on its
    seed + g, and a game's moves depend only on its seed and its players
    (TrainedPolicy seeds its sampling per game), so the records and traces are
    the same however many workers play them."""

    game: Game
    config: TrainConfig
    episode: str
    playMatches: MatchPlayer = matches.playJobs

    def played(self, player: str, *, traced: bool) -> EvaluationGames:
        """`player` playing the run's side against each of its eval opponents:
        each one's games, in their order, and their traces when `traced`."""
        jobs = dict(self._jobs(player, traced=traced))
        workers = self.config.evaluationWorkers
        played = {jobs[job]: match for job, match in self.playMatches(self.game, list(jobs), workers)}
        return _evaluation(played, len(self.config.evaluated))

    def _jobs(self, player: str, *, traced: bool) -> list[tuple[MatchJob, Chunk]]:
        """Each eval opponent's matches, with their places."""
        config = self.config
        shares = gameShares(config.evalGames, [opponent.weight for opponent in config.evaluated])
        jobs = []
        for index, (opponent, games) in enumerate(zip(config.evaluated, shares, strict=True)):
            specs = inOrder(config.side, self.game.sides[0], player, opponent.spec)
            seed = evaluationSeed(config.seed, index)
            for chunk, (first, count) in enumerate(chunks(games, config.evaluationWorkers)):
                job = MatchJob(*specs, count, seed + first, traced=traced, episode=self.episode)
                jobs.append((job, (index, chunk)))
        return jobs


def chunks(games: int, workers: int) -> list[tuple[int, int]]:
    """`games` consecutive games split among up to `workers` matches, near-equal
    (gameShares' rule: the first ones get the remainder), each as its first
    game's index and its number of games."""
    if games == 0:
        return []
    counts = gameShares(games, [1] * min(workers, games))
    firsts = itertools.accumulate(counts[:-1], initial=0)
    return list(zip(firsts, counts, strict=True))


def evaluationSeed(runSeed: int, opponent: int) -> int:
    """The first game's seed of a run's evaluation games against its eval
    opponent at place `opponent`, drawn from the two (no constant of its own):
    runs of one seed play the same evaluation games, runs of another seed
    others, and each opponent its own."""
    return int(np.random.default_rng((runSeed, opponent)).integers(SEEDS))


def gameShares(total: int, weights: Sequence[float]) -> list[int]:
    """`total` games shared by `weights`, in whole games (the largest remainders round up)."""
    whole = sum(weights)
    exact = [total * weight / whole for weight in weights]
    shares = [math.floor(value) for value in exact]
    byRemainder = sorted(range(len(exact)), key=lambda k: shares[k] - exact[k])
    for k in byRemainder[: total - sum(shares)]:
        shares[k] += 1
    return shares


def _evaluation(played: dict[Chunk, PlayedMatch], opponents: int) -> EvaluationGames:
    """The matches joined in game order: each eval opponent's games counted
    (an opponent given no games, an empty tally), and the traces of the
    opponents in their order, each one's matches in theirs."""
    tallies, traces = [Tally() for _ in range(opponents)], []
    for (opponent, _), match in sorted(played.items(), key=lambda item: item[0]):
        tallies[opponent] += match.tally
        if match.trace is not None:
            traces.append(match.trace)
    return EvaluationGames(tallies, traces)
