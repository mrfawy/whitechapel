"""The training run (training/train.py) and its pieces."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tianshou")  # needs the train group

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import agents
from agents.checkpoint import Checkpoint
from agents.networks import NetworkKind, NetworkSpec
from agents.paths import SERVER
from core.metrics import WIN, rateKey
from core.policy import Policy
from rl.reward_config import RewardConfig
from rl.side import Side
from rl.whitechapel_game import ARREST
from tests.rl.whitechapel import GAME, GAME_OPTION, whitechapelEnv
from training import paths, train
from training.envs import envFactory, randomRate
from training.evaluation_tracker import EvaluationTracker
from training.ppo_config import PPOConfig
from training.tally import Tally
from training.train import parseArgs, runName, startCheckpoint
from training.train_config import TrainConfig
from training.train_request import TrainRequest


def makePolicy(side: Side, spec: str) -> Policy:
    return agents.makePolicy(GAME, side, spec)


def configOf(*flags: str) -> TrainConfig:
    """The TrainConfig the training command makes of these flags, on Whitechapel."""
    return train.configOf(GAME, parseArgs(GAME, [*GAME_OPTION, *flags]))


def test_a_rate_has_a_key_in_checkpoints_and_tensorboard():
    assert (rateKey(WIN), rateKey(ARREST)) == ("win_rate", "arrest_rate")  # checkpoint meta keys


def test_random_baseline_counts_real_outcomes():
    makeEnv = envFactory(GAME, Side.jack, makePolicy(Side.police, "random"), "night", None, None)
    assert not whitechapelEnv(makeEnv()).policeBelief  # nobody reads it: off, and its shaping with it
    r = randomRate(makeEnv, Side.jack, WIN, episodes=5)
    assert 0.0 <= r <= 1.0
    # the police learn with belief on; the tally sees every arrest
    shortestPath = makePolicy(Side.jack, "shortest_path")
    makeEnv = envFactory(GAME, Side.police, shortestPath, "night", None, RewardConfig())
    assert whitechapelEnv(makeEnv()).policeBelief
    arrestRate = randomRate(makeEnv, Side.police, ARREST, episodes=5)
    assert 0.0 <= arrestRate <= 1.0


def test_the_command_line_becomes_a_train_config():
    config = configOf(
        *["--side", "police", "--opponent", "evasive", "--episode", "game", "--metric", "arrest", "--pass-at", "0.7"],
        *["--decisions", "5000", "--epoch", "1000", "--envs", "2", "--eval-episodes", "8", "--seed", "4"],
        *["--fixed-seed", "3", "--jack-distance", "0.5", "--police-distance", "0.25", "--net", "gat"],
        *["--layers", "2", "--hidden", "32", "--full-budget", "--learning-rate", "1e-4"],
    )
    assert config == TrainConfig(
        side=Side.police,
        opponentLabel="evasive",
        episode="game",
        metric=ARREST,
        passAt=0.7,
        fullBudget=True,
        decisions=5000,
        epoch=1000,
        envs=2,
        evalEpisodes=8,
        seed=4,
        fixedSeed=3,
        rewards=RewardConfig(jackDistance=0.5, policeDistance=0.25),
        network=NetworkSpec(NetworkKind.gat, hidden=32, layers=2),
        ppo=PPOConfig(learningRate=1e-4),
    )
    defaults = configOf()
    # the flags' defaults are TrainConfig's, the game's first side, shortest episode and default rewards
    assert defaults == TrainConfig(side=Side.jack, episode="night", rewards=RewardConfig(), network=NetworkSpec())
    assert defaults.network == NetworkSpec(NetworkKind.gnn, hidden=64, layers=3)  # the decided defaults
    assert configOf("--net", "mlp").network == NetworkSpec(NetworkKind.mlp, hidden=256)
    flags = ["--layers", "2", "--hidden", "32", "--head-width", "64", "--head-layers", "3"]
    assert configOf(*flags).network == NetworkSpec(NetworkKind.gnn, hidden=32, layers=2, headWidth=64, headLayers=3)


def test_the_repos_train_config_is_a_train_config_and_a_typed_flag_wins():
    file = str(SERVER / "config" / "train.toml")
    assert configOf("--config", file).opponentLabel == "heuristic"
    assert configOf("--config", file, "--opponent", "evasive").opponentLabel == "evasive"


def test_full_budget_flag_disables_the_early_stop():
    assert configOf("--full-budget").fullBudget
    assert not configOf().fullBudget
    assert not configOf("--full-budget", "--no-full-budget").fullBudget


def test_a_run_starts_from_a_new_network_or_a_checkpoint_not_both():
    assert configOf("--init", "x.pt", "--net", "mlp").network is None  # the checkpoint's network wins
    with pytest.raises(ValueError, match="not both"):
        TrainConfig(side=Side.jack, network=NetworkSpec(), init="x.pt")


def test_a_run_refuses_an_episode_or_metric_the_game_does_not_have():
    for config in (TrainConfig(side=Side.jack, episode="week"), TrainConfig(side=Side.jack, metric="escape")):
        with pytest.raises(ValueError, match="has the episodes night, game and the metrics win, arrest"):
            train.run(TrainRequest(game=GAME, config=config, opponent=makePolicy(Side.police, "random")))


def test_a_config_records_plain_values():
    config = TrainConfig(side=Side.jack, episode="night", rewards=RewardConfig(), network=NetworkSpec(NetworkKind.gat))
    record = config.record()
    assert record["side"] == "jack" and record["episode"] == "night" and record["metric"] == "win"
    assert record["network"] == {"kind": "gat", "hidden": 64, "layers": 3, "headWidth": 0, "headLayers": 2}
    assert record["ppo"] == {
        "learningRate": 3e-4,
        "gaeLambda": 0.95,
        "clip": 0.2,
        "entropy": 0.01,
        "valueWeight": 0.5,
        "maxGradNorm": 0.5,
        "buffer": 4096,
        "collectSteps": 2048,
        "repetitions": 4,
        "batchSize": 256,
    }
    assert record["rewards"]["jackDistance"] == 1.0 and PPOConfig().learningRate == 3e-4


def test_run_names_say_what_is_trained():
    config = TrainConfig(side=Side.police, opponentLabel="training/checkpoints/jack-run/best.pt", episode="game")
    name = runName(config, NetworkSpec(NetworkKind.gnn, layers=2), "game")
    assert name.startswith("police-vs-jack-run-gnn2-game-")
    fixed = runName(TrainConfig(side=Side.jack, fixedSeed=3), NetworkSpec(NetworkKind.mlp), "night")
    assert fixed.startswith("jack-vs-random-mlp-night-fixed3-")
    slower = runName(TrainConfig(side=Side.jack, init="x.pt", ppo=PPOConfig(learningRate=1e-4)), NetworkSpec(), "night")
    assert slower.startswith("jack-vs-random-gnn3-night-init-lr0.0001-")  # PPO's default rate is left out


def test_init_takes_the_checkpoints_shape_and_side(tmp_path):
    path = tmp_path / "jack.pt"
    Checkpoint.new(GAME, Side.jack, NetworkSpec(NetworkKind.gnn, hidden=16, layers=1), {"run": "j0"}).save(path)

    config = configOf("--init", str(path), "--layers", "3", "--hidden", "64")
    ck = startCheckpoint(config)
    assert ck is not None and ck.network == NetworkSpec(NetworkKind.gnn, 16, 1) and ck.meta["run"] == "j0"
    assert "-init-" in runName(config, ck.network, "night")
    with pytest.raises(ValueError, match="jack checkpoint"):
        startCheckpoint(TrainConfig(side=Side.police, init=str(path)))


class TalliesOfTwoEnvs:
    """Stands in for the test envs (SubprocVectorEnv): two envs' attributes, set and read by name."""

    def __init__(self, tallies: list[Tally]):
        self.attributes = {"tally": tallies}

    def set_env_attr(self, key, value):
        self.attributes[key] = [value, value]

    def get_env_attr(self, key):
        return self.attributes[key]


class Scalars:
    """Stands in for TensorBoard's SummaryWriter: the scalars written."""

    def __init__(self):
        self.written = []

    def add_scalar(self, tag, value, step):
        self.written.append((tag, value, step))


def test_an_evaluation_reads_the_test_envs_tallies_and_resets_them_before_the_next():
    played = [Tally(3, {"jack": 1, "police": 2}, {ARREST: 2}), Tally(2, {"jack": 1, "police": 1})]
    envs, writer = TalliesOfTwoEnvs(played), Scalars()
    tracker = EvaluationTracker(envs, writer, Side.police, WIN, baseline=0.1, passAt=0.5)
    tracker.beforeTest(epoch=1, decisions=2048)
    assert envs.attributes == {"tally": [Tally(), Tally()]}
    envs.attributes["tally"] = played
    assert tracker.evaluate(None) == pytest.approx(3 / 5) and tracker.lastRate == pytest.approx(3 / 5)
    assert writer.written == [("eval/win_rate", pytest.approx(0.6), 2048)] and tracker.decisions == 2048
    tracker.beforeTest(epoch=0, decisions=None)  # the evaluation before any training
    assert tracker.decisions == 0
    assert tracker.curve == [(2048, pytest.approx(0.6))]  # every evaluation, for the run's records


@pytest.mark.slow
def test_workers_with_a_network_opponent_do_not_hang(tmp_path):
    # Forked workers copy the parent's PyTorch locks; once the parent has used
    # PyTorch, a worker running a network opponent could wait on one forever.
    # vectorEnv starts its workers with spawn. The scenario runs as its own
    # process (scripts/workers_with_a_network_opponent.py), so a hang fails this
    # test with a timeout instead of freezing the suite.
    server = Path(__file__).resolve().parents[2]
    script = Path(__file__).parent / "scripts" / "workers_with_a_network_opponent.py"
    env = {**os.environ, "PYTHONPATH": str(server)}
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "police.pt")],
        cwd=server,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0 and "finished" in result.stdout, result.stderr[-2000:]


@pytest.mark.slow
def test_a_short_run_trains_evaluates_and_saves_both_networks(tmp_path, monkeypatch):
    # the whole run() wiring: PPO, the worker envs, evaluation, TensorBoard, checkpoints
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=Side.jack,
        opponentLabel="random",
        episode="night",
        fixedSeed=3,
        fullBudget=True,
        decisions=2048,
        epoch=2048,
        envs=1,
        evalEpisodes=2,
        network=NetworkSpec(NetworkKind.mlp, hidden=8),
    )
    request = TrainRequest(game=GAME, config=config, opponent=makePolicy(Side.police, "random"), runPrefix="smoke")
    result = train.run(request)
    assert result.run.startswith("smoke-jack-vs-random-mlp-night-fixed3-")
    assert result.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (result.best, result.last):
        assert makePolicy(Side.jack, str(path)).side == Side.jack  # both load and play Jack
    assert 0.0 <= result.lastRate <= 1.0 and result.randomRate == 0.0  # a random Jack never escapes
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    assert len(events.Scalars("eval/win_rate")) >= 2
    meta = Checkpoint.load(result.last).meta
    assert meta["run"] == result.run and meta["win_rate"] == result.lastRate and meta["metric"] == "win"
    assert meta["config"] == config.record() and meta["decisions"] >= 2048
