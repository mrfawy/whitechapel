"""Connect Four with the trainer: the repo's config files for it, and a tiny
PPO run of the flat network that learns against the random bot from either seat
(the trainer's own tests run on the toy games, packages/train/tests/)."""

from pathlib import Path

import pytest

from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.agents.networks import NetworkSpec
from thoth.core.config_arguments import parseWithConfig
from thoth.core.seats import populations
from thoth.research.harness import Harness
from thoth.research.run_length import RunLength
from thoth.train import paths, train
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.league import __main__ as league
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from thoth.train.weighted_opponent import WeightedOpponent

GAME = ConnectFourGame()
CONFIG = Path(__file__).resolve().parents[2] / "packages" / "train" / "config" / "connect-four"


def test_the_repos_connect_four_configs_train_one_player_for_both_seats():
    config = train.configOf(GAME, train.parseArgs(GAME, ["--config", str(CONFIG / "train.toml")]))
    assert config.side == ConnectFourSide.red and config.network == NetworkSpec.of("mlp", hidden=128)
    parser = league.commandParser(GAME)
    leagueConfig = league.leagueConfigOf(GAME, parseWithConfig(parser, ["--config", str(CONFIG / "league.toml")]))
    assert list(leagueConfig.sides) == [side.value for side in populations(GAME)] == ["red"]
    red = leagueConfig.side(ConnectFourSide.red)
    assert red.base == "new" and red.network == config.network  # self-play from a new network, the run's shape


def test_the_repos_connect_four_study_measures_one_population_against_the_bots():
    harness = Harness.forGame("connect_four")
    assert harness.run == RunLength(budget=100_000, patience=3, evalEvery=20_000, evalGames=200)
    assert (harness.benchmark, harness.totalBudget) == (1, 2_000_000)
    benchmark = Benchmark.load(GAME, harness.benchmark)
    assert list(benchmark.pools) == ["red"] and benchmark.games == 200
    yellow = [member.label for member in benchmark.pool(GAME, ConnectFourSide.yellow)]
    assert yellow == ["random", "greedy"]  # either seat's agent: the one population's pool


@pytest.mark.slow
def test_a_tiny_ppo_run_of_the_flat_network_learns_to_beat_random(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ConnectFourSide.red,
        trainingOpponents=(WeightedOpponent("random"),),
        evalGames=200,
        envs=2,
        evalWorkers=1,
        seed=3,
        telemetry=False,
        network=NetworkSpec.of("mlp", hidden=64),
        ppo=PPOConfig(collectSteps=1024, buffer=2048),
        schedule=PPOSchedule(budget=30_720, evalEvery=10_240, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config, checkpoints=tmp_path / "checkpoints"))
    first, last = result.evaluations[0].total, result.evaluations[-1].total
    assert last.estimate().clearlyAbove(first.estimate()), [evaluation.total.rate for evaluation in result.evaluations]
