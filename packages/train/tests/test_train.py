"""The training run (train/train.py) and its pieces."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from packages.train.tests.toy_learner import toyEnv
from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN, rateKey
from whitechapel.core.policy import Policy
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_game import CATCH
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths, train
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.envs import envFactory, randomRate
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.tally import Tally
from whitechapel.train.train import parseArgs, runName, startCheckpoint
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.weighted_opponent import WeightedOpponent


def makePolicy(side: ToySide, spec: str) -> Policy:
    return agents.makePolicy(GAME, side, spec)


def alone(policy: Policy) -> PolicyMix:
    """One opponent, as a run's opponents are made."""
    return PolicyMix([policy], [1.0])


def configOf(*flags: str) -> TrainConfig:
    """The TrainConfig the training command makes of these flags, on the toy game."""
    return train.configOf(GAME, parseArgs(GAME, [*GAME_OPTION, *flags]))


def test_a_rate_has_a_key_in_checkpoints_and_tensorboard():
    assert (rateKey(WIN), rateKey(CATCH)) == ("win_rate", "catch_rate")  # checkpoint meta keys


def test_random_baseline_counts_real_outcomes():
    makeEnv = envFactory(GAME, ToySide.runner, alone(makePolicy(ToySide.chaser, "random")), EnvSettings("short"))
    assert not toyEnv(makeEnv()).keepsTrail  # nobody reads it: off
    r = randomRate(makeEnv, ToySide.runner, WIN, episodes=5)
    assert 0.0 <= r <= 1.0
    # the chaser learns with the trail on; the tally sees every catch
    greedy = makePolicy(ToySide.runner, "greedy")
    makeEnv = envFactory(GAME, ToySide.chaser, alone(greedy), EnvSettings("short", rewards=ToyRewards()))
    assert toyEnv(makeEnv()).keepsTrail
    catchRate = randomRate(makeEnv, ToySide.chaser, CATCH, episodes=5)
    assert 0.0 <= catchRate <= 1.0


def test_the_command_line_becomes_a_train_config():
    config = configOf(
        *["--side", "chaser", "--opponent", "greedy", "--episode", "full", "--metric", "catch", "--pass-at", "0.7"],
        *["--decisions", "5000", "--epoch", "1000", "--envs", "2", "--eval-episodes", "8", "--seed", "4"],
        *["--fixed-seed", "3", "--runner-distance", "0.5", "--actor-net", "gat"],
        *["--actor-layers", "2", "--actor-hidden", "32", "--full-budget", "--learning-rate", "1e-4"],
    )
    assert config == TrainConfig(
        side=ToySide.chaser,
        trainingOpponents=(WeightedOpponent("greedy"),),
        episode="full",
        metric=CATCH,
        passAt=0.7,
        fullBudget=True,
        decisions=5000,
        epoch=1000,
        envs=2,
        evalEpisodes=8,
        seed=4,
        fixedSeed=3,
        rewards=ToyRewards(runnerDistance=0.5),
        network=NetworkSpec.of("gat", hidden=32, layers=2),
        ppo=PPOConfig(learningRate=1e-4),
    )
    defaults = configOf()
    # the flags' defaults are TrainConfig's, the game's first side, shortest episode and default rewards
    assert defaults == TrainConfig(side=ToySide.runner, episode="short", rewards=ToyRewards(), network=NetworkSpec())
    assert defaults.network == NetworkSpec.of("gnn", hidden=64, layers=3)  # the decided defaults
    assert configOf("--actor-net", "mlp").network == NetworkSpec.of("mlp", hidden=256)
    flags = ["--actor-layers", "2", "--actor-hidden", "32", "--actor-head-width", "64", "--actor-head-layers", "3"]
    assert configOf(*flags).network == NetworkSpec.of("gnn", hidden=32, layers=2, headWidth=64, headLayers=3)


def test_every_ppo_setting_and_reward_weight_is_an_option():
    config = configOf("--gae-lambda", "0.98", "--batch-size", "128", "--gamma-chaser", "0.9", "--outcome", "2")
    assert config.ppo == PPOConfig(gaeLambda=0.98, batchSize=128)
    assert config.rewards == ToyRewards(gammaChaser=0.9, outcome=2.0)


def test_the_auxiliary_heads_and_their_step_are_options():
    config = configOf("--actor-auxiliary", "--auxiliary-passes", "1", "--auxiliary-clone-weight", "0.5")
    assert config.network == NetworkSpec.of("gnn", auxiliary=True)
    assert config.auxiliary == AuxiliaryConfig(passes=1, cloneWeight=0.5)
    assert configOf("--learning-rate", "1e-4").auxiliary == AuxiliaryConfig()  # PPO's settings are its own


def test_a_config_file_is_a_train_config_and_a_typed_flag_wins(tmp_path):
    file = tmp_path / "train.toml"
    file.write_text(f'game = "{GAME_OPTION[1]}"\nside = "chaser"\nopponent = "greedy"\nepisode = "full"\n')
    assert configOf("--config", str(file)).trainingOpponents == (WeightedOpponent("greedy"),)
    assert configOf("--config", str(file)).side == ToySide.chaser
    assert configOf("--config", str(file), "--opponent", "random").trainingOpponents == (WeightedOpponent("random"),)


def test_the_training_and_eval_opponents_are_specs_with_optional_weights():
    config = configOf("--training-opponents", "greedy:3", "random", "--eval-opponents", "random", "x/y/z/w.pt:0.5")
    assert config.trainingOpponents == (WeightedOpponent("greedy", 3.0), WeightedOpponent("random", 1.0))
    assert config.evalOpponents == (WeightedOpponent("random"), WeightedOpponent("x/y/z/w.pt", 0.5))
    assert config.evaluated == config.evalOpponents and config.against == "mix"
    assert [o.label for o in config.evaluated] == ["random", "y-z-w"]  # a checkpoint by its path's last parts
    alone = configOf("--opponent", "greedy")
    assert alone.trainingOpponents == (WeightedOpponent("greedy"),) and alone.evaluated == alone.trainingOpponents
    assert configOf().trainingOpponents == (WeightedOpponent("random"),)  # TrainConfig's default


def test_the_opponents_are_lists_in_a_config_file(tmp_path):
    file = tmp_path / "train.toml"
    file.write_text('training-opponents = ["greedy"]\neval-opponents = ["greedy:2", "random"]\nrun-label = "try"\n')
    config = configOf("--config", str(file))
    assert config.trainingOpponents == (WeightedOpponent("greedy"),) and config.runLabel == "try"
    assert config.evalOpponents == (WeightedOpponent("greedy", 2.0), WeightedOpponent("random"))


def test_an_opponent_and_training_opponents_together_or_a_bad_weight_are_refused():
    with pytest.raises(ValueError, match="--opponent is short for one --training-opponents"):
        configOf("--opponent", "greedy", "--training-opponents", "random")
    with pytest.raises(ValueError, match="spec or spec:weight, not 'greedy:lots'"):
        configOf("--training-opponents", "greedy:lots")
    with pytest.raises(ValueError, match="at least one opponent"):
        configOf("--training-opponents")


def test_full_budget_flag_disables_the_early_stop():
    assert configOf("--full-budget").fullBudget
    assert not configOf().fullBudget
    assert not configOf("--full-budget", "--no-full-budget").fullBudget


def test_the_critic_options_take_the_actors_values_unless_set():
    assert configOf("--actor-hidden", "32").network == NetworkSpec.of(hidden=32)  # no critic of its own
    network = configOf("--actor-hidden", "32", "--actor-head-width", "64", "--critic-layers", "1").network
    assert network == NetworkSpec.of(hidden=32, headWidth=64, critic=NetworkSpec.of(hidden=32, layers=1, headWidth=64))


def test_a_critic_of_another_kind_takes_only_the_actors_values_its_kind_has():
    network = configOf("--actor-hidden", "32", "--actor-head-width", "64", "--critic-net", "mlp").network
    assert network == NetworkSpec.of(hidden=32, headWidth=64, critic=NetworkSpec.of("mlp", hidden=32))
    with pytest.raises(ValueError, match="a mlp network has no layers: its shape is hidden"):
        configOf("--actor-net", "mlp", "--actor-layers", "2")  # a value the kind has no field for is an error


def test_a_run_starts_from_a_new_network_or_a_checkpoint_not_both():
    assert configOf("--init", "x.pt", "--actor-net", "mlp").network is None  # the checkpoint's network wins
    with pytest.raises(ValueError, match="not both"):
        TrainConfig(side=ToySide.runner, network=NetworkSpec(), init="x.pt")


def test_a_run_refuses_an_episode_or_metric_the_game_does_not_have():
    for config in (TrainConfig(side=ToySide.runner, episode="week"), TrainConfig(side=ToySide.runner, metric="escape")):
        with pytest.raises(ValueError, match="has the episodes short, full and the metrics win, catch"):
            train.run(TrainRequest(game=GAME, config=config))


def test_a_config_records_plain_values():
    config = TrainConfig(side=ToySide.runner, episode="short", rewards=ToyRewards(), network=NetworkSpec.of("gat"))
    record = config.record()
    assert record["side"] == "runner" and record["episode"] == "short" and record["metric"] == "win"
    shape = {"layers": 3, "hidden": 64, "headWidth": 0, "headLayers": 2, "auxiliary": False}
    assert record["network"] == {"kind": "gat", "shape": shape, "critic": None}  # None: the critic has the actor's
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
    assert record["rewards"]["runnerDistance"] == 0.0 and PPOConfig().learningRate == 3e-4
    assert record["auxiliary"] == {"passes": 2, "learningRate": 3e-4, "weight": 1.0, "cloneWeight": 1.0}
    assert record["trainingOpponents"] == [{"spec": "random", "weight": 1.0}] and record["evalOpponents"] == []


def test_run_names_say_what_is_trained():
    config = TrainConfig(side=ToySide.chaser, opponentLabel="training/checkpoints/runner-run/best.pt", episode="full")
    name = runName(config, NetworkSpec.of("gnn", layers=2), "full")
    assert name.startswith("chaser-vs-runner-run-gnn2-full-")
    fixed = runName(TrainConfig(side=ToySide.runner, fixedSeed=3), NetworkSpec.of("mlp"), "short")
    assert fixed.startswith("runner-vs-random-mlp-short-fixed3-")
    slower = TrainConfig(side=ToySide.runner, init="x.pt", ppo=PPOConfig(learningRate=1e-4))
    assert runName(slower, NetworkSpec(), "short").startswith(
        "runner-vs-random-gnn3-short-init-lr0.0001-"
    )  # PPO's default rate is left out
    labelled = TrainConfig(side=ToySide.runner, trainingOpponents=(WeightedOpponent("greedy"),), runLabel="shapers-a")
    assert runName(labelled, NetworkSpec(), "short").startswith("shapers-a-runner-vs-greedy-gnn3-short-")


def test_init_takes_the_checkpoints_shape_and_side(tmp_path):
    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("gnn", hidden=16, layers=1), {"run": "r0"}).save(path)

    config = configOf("--init", str(path), "--actor-layers", "3", "--actor-hidden", "64")
    ck = startCheckpoint(config)
    assert ck is not None and ck.network == NetworkSpec.of("gnn", hidden=16, layers=1) and ck.meta["run"] == "r0"
    assert "-init-" in runName(config, ck.network, "short")
    with pytest.raises(ValueError, match="runner checkpoint"):
        startCheckpoint(TrainConfig(side=ToySide.chaser, init=str(path)))


class TalliesOfTwoEnvs:
    """Stands in for the test envs (SubprocVectorEnv): two envs' attributes, set and read by name."""

    def __init__(self, tallies: list[list[Tally]]):
        self.attributes = {"tallies": tallies}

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
    played = [[Tally(3, {"runner": 1, "chaser": 2}, {CATCH: 2})], [Tally(2, {"runner": 1, "chaser": 1})]]
    envs, writer = TalliesOfTwoEnvs(played), Scalars()
    tracker = EvaluationTracker(envs, writer, ToySide.chaser, PassBar(WIN, baseline=0.1, passAt=0.5), ["greedy"])
    tracker.beforeTest(epoch=1, decisions=2048)
    assert envs.attributes == {"tallies": [[Tally()], [Tally()]]}
    envs.attributes["tallies"] = played
    assert tracker.evaluate(None) == pytest.approx(3 / 5) and tracker.lastRate == pytest.approx(3 / 5)
    assert writer.written[0] == ("eval/win_rate", pytest.approx(0.6), 2048) and tracker.decisions == 2048
    tracker.beforeTest(epoch=0, decisions=None)  # the evaluation before any training
    assert tracker.decisions == 0
    assert tracker.curve == [(2048, pytest.approx(0.6))]  # every evaluation, for the run's records


def test_an_evaluation_reports_each_opponents_rate_and_all_their_games_together():
    greedy, random = Tally(4, {"chaser": 3, "runner": 1}), Tally(6, {"chaser": 1, "runner": 5})
    envs, writer = TalliesOfTwoEnvs([[greedy, random], [Tally(), Tally()]]), Scalars()
    tracker = EvaluationTracker(envs, writer, ToySide.chaser, PassBar(WIN, 0.1, 0.5), ["greedy", "y-z-w"])
    assert tracker.evaluate(None) == pytest.approx(4 / 10)  # every game, the opponents drawn by weight
    assert writer.written == [
        ("eval/win_rate", pytest.approx(0.4), 0),
        ("eval/greedy/win_rate", pytest.approx(0.75), 0),
        ("eval/y-z-w/win_rate", pytest.approx(1 / 6), 0),
    ]


@pytest.mark.slow
def test_workers_with_a_network_opponent_do_not_hang(tmp_path):
    # Forked workers copy the parent's PyTorch locks; once the parent has used
    # PyTorch, a worker running a network opponent could wait on one forever.
    # vectorEnv starts its workers with spawn. The scenario runs as its own
    # process (scripts/workers_with_a_network_opponent.py), so a hang fails this
    # test with a timeout instead of freezing the suite.
    script = Path(__file__).parent / "scripts" / "workers_with_a_network_opponent.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "chaser.pt")],
        cwd=tmp_path,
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
        side=ToySide.runner,
        runLabel="smoke",
        episode="short",
        fixedSeed=3,
        fullBudget=True,
        decisions=2048,
        epoch=2048,
        envs=1,
        evalEpisodes=2,
        network=NetworkSpec.of("mlp", hidden=8),
    )
    request = TrainRequest(game=GAME, config=config)
    result = train.run(request)
    assert result.run.startswith("smoke-runner-vs-random-mlp-short-fixed3-")
    assert result.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (result.best, result.last):
        assert makePolicy(ToySide.runner, str(path)).side == ToySide.runner  # both load and play the runner
    assert 0.0 <= result.lastRate <= 1.0 and 0.0 <= result.randomRate <= 1.0
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    assert len(events.Scalars("eval/win_rate")) >= 2
    meta = Checkpoint.load(result.last).meta
    assert meta["run"] == result.run and meta["win_rate"] == result.lastRate and meta["metric"] == "win"
    assert meta["config"] == config.record() and meta["decisions"] >= 2048


@pytest.mark.slow
def test_a_run_with_auxiliary_heads_teaches_them_and_the_guard_holds_the_policy(tmp_path, monkeypatch):
    # the chaser's heads learn where home is (which only its critic reads), logged next to PPO's losses
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.chaser,
        trainingOpponents=(WeightedOpponent("greedy"),),
        episode="full",
        fullBudget=True,
        decisions=4096,
        epoch=4096,
        envs=1,
        evalEpisodes=2,
        network=NetworkSpec.of("gnn", hidden=16, layers=1, auxiliary=True),
        ppo=PPOConfig(collectSteps=512, buffer=512, batchSize=64),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    losses = [e.value for e in events.Scalars("update/auxiliary/home/loss")]
    assert len(losses) == 8 and losses[-1] < losses[0] - 0.2
    assert all(0 < e.value < 8 for e in events.Scalars("update/auxiliary/home/one_of_n"))  # one of 8 cells at worst
    assert all(e.value < 0.01 for e in events.Scalars("update/auxiliary/kl"))  # the policy stays where PPO left it
    saved = Checkpoint.load(result.last)
    assert saved.network == config.network and any(key.startswith("auxiliaryHeads.home.") for key in saved.actor)


@pytest.mark.slow
def test_a_budget_of_zero_evaluates_the_start_network_and_saves_it_unchanged(tmp_path, monkeypatch):
    # a league's skipped side, or a network measured against eval opponents: its runs happen and are evaluated,
    # each eval opponent apart, and its weights never change
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    start = tmp_path / "start.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {"run": "r0"}).save(start)
    config = TrainConfig(
        side=ToySide.runner,
        episode="short",
        fullBudget=True,
        decisions=0,
        epoch=0,
        envs=1,
        evalEpisodes=4,
        init=str(start),
        evalOpponents=(WeightedOpponent("random"), WeightedOpponent("greedy")),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    assert [decisions for decisions, _ in result.curve] == [0]  # the evaluation of the start network, only
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert {"eval/win_rate", "eval/random/win_rate", "eval/greedy/win_rate"} <= set(events.Tags()["scalars"])
    before, after = Checkpoint.load(start), Checkpoint.load(result.last)
    assert all(torch.equal(before.actor[k], after.actor[k]) for k in before.actor)
    assert all(torch.equal(before.critic[k], after.critic[k]) for k in before.critic)
    assert Checkpoint.load(result.last).meta["decisions"] == 0
