"""A symmetric game's evaluation (train/evaluation_matches.py, train/evaluation_log.py):
each opponent half its games from each seat, recorded in total, per opponent and per seat."""

from pathlib import Path

import pytest

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.metrics import WIN
from thoth.core.testing.present import present
from thoth.train.evaluation_log import EvaluationLog
from thoth.train.evaluation_matches import EvaluationMatches, evaluationSeed
from thoth.train.matches import matches
from thoth.train.tally import Tally
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


class Jobs:
    """Plays the matches as the matches' player does, one by one, and keeps their jobs."""

    def __init__(self):
        self.jobs = []

    def __call__(self, game, jobs, workers):
        self.jobs += jobs
        return matches.playJobs(game, jobs, 1)


class Scalars:
    """Stands in for TensorBoard's SummaryWriter: the scalars written, by tag."""

    def __init__(self):
        self.written = {}

    def add_scalar(self, tag, value, step):
        self.written[tag] = value


def network(tmp_path: Path) -> str:
    path = tmp_path / "cross.pt"
    Checkpoint.new(TICTACTOE, CROSS, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    return str(path)


def test_each_opponent_plays_half_its_games_from_each_seat_the_first_seats_first(tmp_path):
    player = network(tmp_path)
    config = TrainConfig(
        side=CROSS, seed=4, trainingOpponents=(WeightedOpponent("random"),), evalGames=11, evalWorkers=1
    )
    played = Jobs()
    games = EvaluationMatches(TICTACTOE, config, "game", played).played(player, traced=True)
    first = evaluationSeed(4, 0)
    jobs = [(job.firstSpec, job.secondSpec, job.games, job.seed - first) for job in played.jobs]
    assert sorted(jobs, key=lambda job: job[3]) == [(player, "random", 6, 0), ("random", player, 5, 6)]
    trace = present(games.trace("eval-0"))
    assert [row.players["cross"] == player for row in trace.games] == [True] * 6 + [False] * 5


def test_an_evaluation_counts_the_learners_games_from_either_seat_as_its_sides(tmp_path):
    config = TrainConfig(side=CROSS, seed=4, trainingOpponents=(WeightedOpponent("random"),), evalGames=10)
    games = EvaluationMatches(TICTACTOE, config, "game", Jobs()).played(network(tmp_path), traced=False)
    (total,) = games.tallies
    assert {seat: tally.games for seat, tally in games.seats.items()} == {"cross": 5, "nought": 5}
    assert total == games.seats["cross"] + games.seats["nought"]
    assert total.rate(WIN, CROSS) == pytest.approx(
        (games.seats["cross"].scoreOf(CROSS) + games.seats["nought"].scoreOf(CROSS)) / 10
    )


def test_each_seats_rate_is_written_when_the_learner_took_several():
    writer = Scalars()
    log = EvaluationLog(writer, CROSS, WIN, baseline=0.1, labels=["random"])
    asCross, asNought = Tally(4, {"cross": 3, "nought": 1}), Tally(4, {"cross": 1, "nought": 2}, draws=1)
    log.record(512, [asCross + asNought], {"cross": asCross, "nought": asNought})
    assert writer.written["eval/seat/cross/win_rate"] == 0.75
    assert writer.written["eval/seat/nought/win_rate"] == pytest.approx(1.5 / 4)
    assert writer.written["eval/win_rate"] == pytest.approx(4.5 / 8)
    alone = Scalars()
    EvaluationLog(alone, CROSS, WIN, baseline=0.1, labels=["random"]).record(512, [asCross], {"cross": asCross})
    assert not any(tag.startswith("eval/seat/") for tag in alone.written)  # one seat: the total says it all


def test_an_evaluation_keeps_each_opponents_games_from_each_seat_as_the_game_counts_them(tmp_path):
    opponents = (WeightedOpponent("random", 0.75), WeightedOpponent("random", 0.25))
    config = TrainConfig(side=CROSS, seed=4, trainingOpponents=opponents, evalGames=20, evalWorkers=2)
    games = EvaluationMatches(TICTACTOE, config, "game", Jobs()).played(network(tmp_path), traced=False)
    seated = {(s.opponent, s.seat): s for s in games.seated}
    # 15 and 5 games, the first seat taking the odd one, each seat's matches (one per worker) joined
    assert {key: s.tally.games for key, s in seated.items()} == {
        (0, CROSS): 8,
        (0, NOUGHT): 7,
        (1, CROSS): 3,
        (1, NOUGHT): 2,
    }
    for opponent in (0, 1):
        asCross, asNought = seated[(opponent, CROSS)], seated[(opponent, NOUGHT)]
        # the game's count: as nought, the learner's wins are the nought seat's
        assert games.tallies[opponent] == asCross.tally + asNought.tally.seenFrom(NOUGHT, CROSS)
        # each from its first game's seed: the cross seat's games come first
        first = evaluationSeed(4, opponent)
        assert (asCross.seed, asNought.seed) == (first, first + asCross.tally.games)
