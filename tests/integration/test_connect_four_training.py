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
from thoth.research.job_types import constraintsOf
from thoth.research.models import JobKind
from thoth.research.run_config import runConfig
from thoth.train import paths, train
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.league import __main__ as league
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from thoth.train.weighted_opponent import WeightedOpponent

GAME = ConnectFourGame()
CONFIG = Path(__file__).resolve().parents[2] / "research" / "connect_four"  # its study settings


def test_the_repos_connect_four_configs_train_one_player_for_both_seats():
    config = train.configOf(GAME, train.parseArgs(GAME, ["--config", str(CONFIG / "train.toml")]))
    assert config.side == ConnectFourSide.red and config.network == NetworkSpec.of("mlp", hidden=128)
    parser = league.commandParser(GAME)
    leagueConfig = league.leagueConfigOf(GAME, parseWithConfig(parser, ["--config", str(CONFIG / "league.toml")]))
    assert list(leagueConfig.sides) == [side.value for side in populations(GAME)] == ["red"]
    red = leagueConfig.side(ConnectFourSide.red)
    assert red.base == "new" and red.network == config.network  # self-play from a new network, the run's shape


def test_the_repos_connect_four_study_constrains_every_runs_length_whatever_a_job_says():
    constraints = constraintsOf(GAME, JobKind.run)
    league = constraintsOf(GAME, JobKind.league).table  # fixed budgets: a run stops on its patience
    assert league == {"generations": 10, "red": {"main-budget": 2_000_000, "exploiter-budget": 2_000_000}}
    job = {"game": "connect_four", "red": {"ppo": {"patience": 9}}}
    lengths = []
    for level in (0, 2, 4, 9):
        run = runConfig(GAME, constraints.overlaid(job, level))
        lengths.append((run.schedule.budget, run.schedule.evalEvery, run.schedule.patience, run.evalGames, run.envs))
    assert lengths == [
        (500_000, 10_000, 3, 200, 4),
        (1_125_000, 22_500, 3, 200, 4),  # times 1.5 a version: 50 evaluations at every level
        (2_000_000, 40_000, 3, 200, 4),  # the caps
        (2_000_000, 40_000, 3, 200, 4),
    ]


def test_the_repos_connect_four_benchmark_anchors_one_population_with_the_bots():
    benchmark = Benchmark.load(GAME)
    assert benchmark.anchors == {"red": ("random", "greedy")} and benchmark.games == 200
    assert benchmark.anchorsOf(ConnectFourSide.red) == ("random", "greedy")  # the one population's first members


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
