"""A run's evaluation games, played as matches (train/matches/), whatever its
objective: a player, by spec, against each of the run's eval opponents, the
eval games shared among them by weight in whole games, each opponent's on seeds
drawn from the run's seed and the opponent's place, each game the run's
episode, split among the run's evaluation workers. In a symmetric game each
opponent's games are shared between the seats as evenly as whole games allow,
the first seat's first. Any two players of a run (its network after each evaluation, its
random baseline, an imitation's teacher), and any two runs of one seed (a
study's jobs compared), play the same games."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from thoth.core.game import Game
from thoth.core.seats import seatsOf
from thoth.core.side import Side
from thoth.core.turn_based_env import SEEDS
from thoth.train.evaluation_games import EvaluationGames
from thoth.train.matches import matches
from thoth.train.matches.match_job import MatchJob, inOrder
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.matches.played_match import PlayedMatch
from thoth.train.seat_games import SeatGames
from thoth.train.tally import Tally
from thoth.train.train_config import TrainConfig

# a match's place in an evaluation: its eval opponent's, the player's seat's (in seatsOf's order), its own among those
Chunk = tuple[int, int, int]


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

    @property
    def seats(self) -> tuple[Side, ...]:
        """The seats the run's player takes: its side, or both of a symmetric game."""
        return seatsOf(self.game, self.config.side)

    def played(self, player: str, *, traced: bool) -> EvaluationGames:
        """`player` playing the run's side against each of its eval opponents:
        each one's games, in their order, and their traces when `traced`."""
        jobs = dict(self._jobs(player, traced=traced))
        workers = self.config.evaluationWorkers
        played = {jobs[job]: (job.seed, match) for job, match in self.playMatches(self.game, list(jobs), workers)}
        return self._evaluation(played)

    def _jobs(self, player: str, *, traced: bool) -> list[tuple[MatchJob, Chunk]]:
        """Each eval opponent's matches, with their places."""
        config = self.config
        shares = gameShares(config.evalGames, [opponent.weight for opponent in config.evaluated])
        jobs = []
        for index, (opponent, games) in enumerate(zip(config.evaluated, shares, strict=True)):
            seed = evaluationSeed(config.seed, index)
            for place, (offset, count) in enumerate(chunks(games, len(self.seats))):
                specs = inOrder(self.seats[place], self.game.sides[0], player, opponent.spec)
                for chunk, (first, played) in enumerate(chunks(count, config.evaluationWorkers)):
                    job = MatchJob(*specs, played, seed + offset + first, traced=traced, episode=self.episode)
                    jobs.append((job, (index, place, chunk)))
        return jobs

    def _evaluation(self, played: dict[Chunk, tuple[int, PlayedMatch]]) -> EvaluationGames:
        """The matches joined in game order: each eval opponent's games counted
        (an opponent given no games, an empty tally) and each seat's, as the
        run's side counts them, the traces of the opponents in their order,
        each one's matches in theirs, and each opponent's games from each seat
        as the game counts them, from its first match's seed."""
        side = self.config.side
        tallies, traces = [Tally() for _ in self.config.evaluated], []
        seats = {seat.value: Tally() for seat in self.seats}
        seated: dict[tuple[int, int], SeatGames] = {}
        for (opponent, place, _), (seed, match) in sorted(played.items(), key=lambda item: item[0]):
            seat = self.seats[place]
            seen = match.tally.seenFrom(seat, side)
            tallies[opponent] += seen
            seats[seat.value] += seen
            earlier = seated.get((opponent, place))
            seated[(opponent, place)] = (
                SeatGames(opponent, seat, match.tally, seed)
                if earlier is None
                else SeatGames(opponent, seat, earlier.tally + match.tally, earlier.seed)
            )
            if match.trace is not None:
                traces.append(match.trace)
        return EvaluationGames(tallies, traces, seats, list(seated.values()))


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
