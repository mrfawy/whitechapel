"""The training run (train/train.py): its two-layer run definition, its
objectives (ppo_run.py, imitation/imitate.py) and their pieces."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from thoth import agents
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.metrics import WIN, rateKey
from thoth.core.policy import Policy
from thoth.core.representation_names import RepresentationNames
from thoth.core.testing.present import present
from thoth.telemetry.trace_files import readTrace
from thoth.train import paths, train
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.evaluation_log import EvaluationLog
from thoth.train.evaluation_matches import EvaluationMatches, chunks, evaluationSeed, gameShares
from thoth.train.imitate_config import ImitateConfig
from thoth.train.matches import matches
from thoth.train.matches.match_job import MatchJob
from thoth.train.objective import Objective
from thoth.train.patience import Patience
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.run_name import runName
from thoth.train.start_checkpoint import startCheckpoint
from thoth.train.tally import Tally
from thoth.train.train import parseArgs
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord
from toychase.toy import GAME, GAME_OPTION
from toychase.toy_game import CATCH
from toychase.toy_rewards import ToyRewards
from toychase.toy_side import ToySide

SEED = ["--seed", "0"]  # a run's seed is fresh unless given: configs compared need the same


def makePolicy(side: ToySide, spec: str) -> Policy:
    return agents.makePolicy(GAME, side, spec)


def configOf(*flags: str) -> TrainConfig:
    """The TrainConfig the training command makes of these flags, on the toy game."""
    return train.configOf(GAME, parseArgs(GAME, [*GAME_OPTION, *SEED, *flags]))


def runConfig(tmp_path: Path, text: str) -> Path:
    """A run config file of `text`, on the toy game."""
    file = tmp_path / "run.toml"
    file.write_text(f'game = "{GAME_OPTION[1]}"\n{text}')
    return file


def test_a_rate_has_a_key_in_checkpoints_and_tensorboard():
    assert (rateKey(WIN), rateKey(CATCH)) == ("win_rate", "catch_rate")  # checkpoint meta keys


def test_the_command_line_becomes_a_train_config():
    config = configOf(
        *["--side", "chaser", "--opponent", "greedy", "--episode", "full", "--metric", "catch"],
        *["--chaser-ppo-budget", "5000", "--chaser-ppo-eval-every", "1000", "--chaser-ppo-patience", "3"],
        *["--envs", "2", "--eval-games", "8", "--seed", "4", "--fixed-seed", "3", "--chaser-actor-net", "gat"],
        *["--chaser-actor-layers", "2", "--chaser-actor-hidden", "32", "--chaser-ppo-learning-rate", "1e-4"],
    )
    assert config == TrainConfig(
        side=ToySide.chaser,
        trainingOpponents=(WeightedOpponent("greedy"),),
        episode="full",
        metric=CATCH,
        envs=2,
        evalGames=8,
        seed=4,
        fixedSeed=3,
        rewards=ToyRewards(),
        network=NetworkSpec.of("gat", hidden=32, layers=2),
        ppo=PPOConfig(learningRate=1e-4),
        schedule=PPOSchedule(budget=5000, evalEvery=1000, patience=3),
    )
    defaults = configOf()
    # the flags' defaults are TrainConfig's, the game's first side and default rewards; a PPO run's
    # episode is the game's shortest once it runs
    assert defaults == TrainConfig(side=ToySide.runner, seed=0, rewards=ToyRewards(), network=NetworkSpec())
    assert defaults.objective == Objective.ppo and defaults.schedule == PPOSchedule(300_000, 50_000, 3)
    assert defaults.network == NetworkSpec.of("gnn", hidden=64, layers=3)  # the decided defaults
    assert configOf("--runner-actor-net", "mlp").network == NetworkSpec.of("mlp", hidden=256)
    flags = ["--runner-actor-layers", "2", "--runner-actor-hidden", "32", "--runner-actor-head-width", "64"]
    shape = configOf(*flags, "--runner-actor-head-layers", "3").network
    assert shape == NetworkSpec.of("gnn", hidden=32, layers=2, headWidth=64, headLayers=3)


def test_a_run_without_a_seed_draws_a_fresh_one_and_keeps_it():
    unseeded = [train.configOf(GAME, parseArgs(GAME, GAME_OPTION)).seed for _ in range(3)]
    assert len(set(unseeded)) > 1  # each command line its own (three draws in a billion all alike: no)
    assert configOf("--seed", "7").seed == 7 and configOf("--seed", "7").record()["seed"] == 7


def test_the_run_takes_the_table_of_the_side_it_trains(tmp_path):
    file = runConfig(
        tmp_path,
        '[runner.ppo]\ngae-lambda = 0.9\nbudget = 1000\n[runner.rewards]\nshaper = "home"\n'
        "[runner.actor]\nhidden = 16\n"
        "[chaser.ppo]\ngae-lambda = 0.99\nbudget = 2000\n[chaser.rewards]\ngamma = 0.8\n[chaser.actor]\nlayers = 1\n",
    )
    runner = configOf("--config", str(file))
    assert runner.side == ToySide.runner and runner.ppo == PPOConfig(gaeLambda=0.9)
    assert runner.schedule.budget == 1000 and runner.rewards == ToyRewards(runnerShaper="home")
    assert runner.network == NetworkSpec.of(hidden=16)
    chaser = configOf("--config", str(file), "--side", "chaser")  # training the other side reads its table
    assert chaser.side == ToySide.chaser and chaser.ppo == PPOConfig(gaeLambda=0.99)
    assert chaser.schedule.budget == 2000 and chaser.rewards == ToyRewards(gammaChaser=0.8)
    assert chaser.network == NetworkSpec.of(layers=1)


def test_the_unused_sides_table_is_checked_too(tmp_path):
    file = runConfig(tmp_path, '[chaser.rewards]\nshaper = "home"\n')  # the runner's shaper
    with pytest.raises(ValueError, match="the chaser has no shaper 'home'"):
        configOf("--config", str(file))  # a runner's run


def test_a_ppo_run_and_an_imitate_run_are_one_config_shape(tmp_path):
    file = runConfig(
        tmp_path,
        'side = "chaser"\ntraining-opponents = ["greedy", "random"]\neval-games = 40\n'
        '[chaser.imitate]\nteacher = "cheater"\npatience = 4\n[chaser.ppo]\nbudget = 4000\n',
    )
    ppo, imitate = configOf("--config", str(file)), configOf("--config", str(file), "--objective", "imitate")
    assert (ppo.objective, imitate.objective) == (Objective.ppo, Objective.imitate)
    assert replace(ppo, objective=Objective.imitate) == imitate  # the same run definition, by another objective
    assert imitate.imitate == ImitateConfig(teacher="cheater", patience=4) and imitate.evalGames == 40


def test_an_imitate_run_needs_a_teacher_and_unweighted_opponents():
    with pytest.raises(ValueError, match=r"set teacher in the \[runner.imitate\] table"):
        configOf("--objective", "imitate")
    with pytest.raises(ValueError, match="plays its training opponents in turn"):
        configOf("--objective", "imitate", "--runner-imitate-teacher", "greedy", "--training-opponents", "x:2", "y")


def test_every_ppo_setting_and_reward_key_is_an_option():
    config = configOf("--runner-ppo-gae-lambda", "0.98", "--runner-ppo-batch-size", "128", "--rewards-outcome", "2")
    assert config.ppo == PPOConfig(gaeLambda=0.98, batchSize=128)
    assert config.rewards == ToyRewards(outcome=2.0)
    assert configOf("--runner-rewards-gamma", "0.9").rewards == ToyRewards(gammaRunner=0.9)


def test_the_auxiliary_heads_and_their_step_are_options():
    config = configOf(
        "--runner-actor-auxiliary", "--runner-auxiliary-passes", "1", "--runner-auxiliary-clone-weight", "0.5"
    )
    assert config.network == NetworkSpec.of("gnn", auxiliary=True)
    assert config.auxiliary == AuxiliaryConfig(passes=1, cloneWeight=0.5)
    assert configOf("--runner-ppo-learning-rate", "1e-4").auxiliary == AuxiliaryConfig()  # PPO's settings are its own


def test_a_config_file_is_a_train_config_and_a_typed_flag_wins(tmp_path):
    file = runConfig(tmp_path, 'side = "chaser"\nopponent = "greedy"\nepisode = "full"\n')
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
    file = runConfig(
        tmp_path, 'training-opponents = ["greedy"]\neval-opponents = ["greedy:2", "random"]\nrun-label = "t"\n'
    )
    config = configOf("--config", str(file))
    assert config.trainingOpponents == (WeightedOpponent("greedy"),) and config.runLabel == "t"
    assert config.evalOpponents == (WeightedOpponent("greedy", 2.0), WeightedOpponent("random"))


def test_an_opponent_and_training_opponents_together_or_a_bad_weight_are_refused():
    with pytest.raises(ValueError, match="--opponent is short for one --training-opponents"):
        configOf("--opponent", "greedy", "--training-opponents", "random")
    with pytest.raises(ValueError, match="spec or spec:weight, not 'greedy:lots'"):
        configOf("--training-opponents", "greedy:lots")
    with pytest.raises(ValueError, match="at least one opponent"):
        configOf("--training-opponents")


def test_a_schedule_refuses_negative_settings_and_evaluations_no_decisions_apart():
    with pytest.raises(ValueError, match="0 or more"):
        PPOSchedule(patience=-1)
    with pytest.raises(ValueError, match="at least 1 decision apart"):
        PPOSchedule(budget=100, evalEvery=0)
    assert PPOSchedule(budget=0, evalEvery=0).budget == 0  # a frozen side: nothing to evaluate between


def test_the_critic_options_take_the_actors_values_unless_set():
    assert configOf("--runner-actor-hidden", "32").network == NetworkSpec.of(hidden=32)  # no critic of its own
    flags = ["--runner-actor-hidden", "32", "--runner-actor-head-width", "64", "--runner-critic-layers", "1"]
    network = configOf(*flags).network
    assert network == NetworkSpec.of(hidden=32, headWidth=64, critic=NetworkSpec.of(hidden=32, layers=1, headWidth=64))


def test_a_critic_of_another_kind_takes_only_the_actors_values_its_kind_has():
    flags = ["--runner-actor-hidden", "32", "--runner-actor-head-width", "64", "--runner-critic-net", "mlp"]
    assert configOf(*flags).network == NetworkSpec.of(hidden=32, headWidth=64, critic=NetworkSpec.of("mlp", hidden=32))
    with pytest.raises(ValueError, match="a mlp network has no layers: its shape is hidden"):
        configOf("--runner-actor-net", "mlp", "--runner-actor-layers", "2")  # a value the kind has no field for


def test_each_role_names_its_representation_and_the_critic_does_not_take_the_actors():
    network = configOf("--runner-actor-net", "mlp", "--runner-actor-representation", "moves").network
    assert network == NetworkSpec.of("mlp", representations=RepresentationNames("moves"))  # its critic, the game's own
    network = configOf("--runner-critic-representation", "truth").network
    assert present(network).representations == RepresentationNames(critic="truth")


def test_a_run_starts_from_a_new_network_or_a_checkpoint_not_both():
    config = configOf("--runner-start", "x.pt", "--runner-actor-net", "mlp")
    assert config.start == "x.pt" and config.network is None  # the checkpoint's network wins
    with pytest.raises(ValueError, match="not both"):
        TrainConfig(side=ToySide.runner, network=NetworkSpec(), start="x.pt")


def test_a_run_refuses_an_episode_or_metric_the_game_does_not_have():
    for config in (TrainConfig(side=ToySide.runner, episode="week"), TrainConfig(side=ToySide.runner, metric="escape")):
        with pytest.raises(ValueError, match="has the episodes short, full and the metrics win, catch"):
            train.run(TrainRequest(game=GAME, config=config))


def test_a_config_records_plain_values():
    config = TrainConfig(side=ToySide.runner, episode="short", rewards=ToyRewards(), network=NetworkSpec.of("gat"))
    record = config.record()
    assert record["side"] == "runner" and record["episode"] == "short" and record["metric"] == "win"
    assert record["objective"] == "ppo" and record["seed"] == config.seed
    shape = {"layers": 3, "hidden": 64, "headWidth": 0, "headLayers": 2, "auxiliary": False}
    representations = {"actor": "default", "critic": "default"}  # the game's own
    network = {"kind": "gat", "shape": shape, "critic": None, "representations": representations}
    assert record["network"] == network  # critic None: the critic has the actor's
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
    assert record["schedule"] == {"budget": 300_000, "evalEvery": 50_000, "patience": 3}
    assert record["imitate"] == {"teacher": None, "patience": 3}
    assert record["rewards"]["runnerShaper"] == "none" and PPOConfig().learningRate == 3e-4
    assert record["auxiliary"] == {"passes": 2, "learningRate": 3e-4, "weight": 1.0, "cloneWeight": 1.0}
    assert record["trainingOpponents"] == [{"spec": "random", "weight": 1.0}] and record["evalOpponents"] == []


def test_run_names_say_what_is_trained():
    config = TrainConfig(side=ToySide.chaser, opponentLabel="training/checkpoints/runner-run/best.pt", episode="full")
    name = runName(config, NetworkSpec.of("gnn", layers=2), "full")
    assert name.startswith("chaser-vs-runner-run-gnn2-full-")
    fixed = runName(TrainConfig(side=ToySide.runner, fixedSeed=3), NetworkSpec.of("mlp"), "short")
    assert fixed.startswith("runner-vs-random-mlp-short-fixed3-")
    slower = TrainConfig(side=ToySide.runner, start="x.pt", ppo=PPOConfig(learningRate=1e-4))
    assert runName(slower, NetworkSpec(), "short").startswith(
        "runner-vs-random-gnn3-short-init-lr0.0001-"
    )  # PPO's default rate is left out
    labelled = TrainConfig(side=ToySide.runner, trainingOpponents=(WeightedOpponent("greedy"),), runLabel="shapers-a")
    assert runName(labelled, NetworkSpec(), "short").startswith("shapers-a-runner-vs-greedy-gnn3-short-")
    copy = TrainConfig(side=ToySide.runner, objective=Objective.imitate, imitate=ImitateConfig(teacher="greedy"))
    assert runName(copy, NetworkSpec(), "full").startswith("runner-vs-random-gnn3-full-imitate-")


def test_start_takes_the_checkpoints_shape_and_side(tmp_path):
    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("gnn", hidden=16, layers=1), {"run": "r0"}).save(path)

    config = configOf("--runner-start", str(path), "--runner-actor-layers", "3", "--runner-actor-hidden", "64")
    ck = startCheckpoint(config)
    assert ck is not None and ck.network == NetworkSpec.of("gnn", hidden=16, layers=1) and ck.meta["run"] == "r0"
    assert "-init-" in runName(config, ck.network, "short")
    with pytest.raises(ValueError, match="runner checkpoint"):
        startCheckpoint(TrainConfig(side=ToySide.chaser, start=str(path)))


# ---------- evaluations and patience ----------


class Scalars:
    """Stands in for TensorBoard's SummaryWriter: the scalars written."""

    def __init__(self):
        self.written = []

    def add_scalar(self, tag, value, step):
        self.written.append((tag, value, step))


class RecordedMatches:
    """Stands in for the matches' player (a MatchPlayer): plays the matches as
    it does, one by one, and keeps each call's jobs and workers."""

    def __init__(self):
        self.calls: list[tuple[list[MatchJob], int]] = []

    def __call__(self, game, jobs, workers):
        self.calls.append((list(jobs), workers))
        return matches.playJobs(game, jobs, 1)


def seedsOf(recorded: RecordedMatches) -> list[list[int]]:
    """Each call's matches' first seeds."""
    return [[job.seed for job in jobs] for jobs, _ in recorded.calls]


def evaluationOf(config: TrainConfig, episode: str = "full") -> tuple[EvaluationMatches, RecordedMatches]:
    recorded = RecordedMatches()
    return EvaluationMatches(GAME, config, episode, recorded), recorded


def test_an_evaluation_records_each_opponents_rate_and_all_their_games_together():
    writer = Scalars()
    evaluations = EvaluationLog(writer, ToySide.chaser, WIN, baseline=0.1, labels=["greedy", "y-z-w"])
    greedy, random = Tally(4, {"chaser": 3, "runner": 1}), Tally(6, {"chaser": 1, "runner": 5})
    assert evaluations.record(2048, [greedy, random]).rate == pytest.approx(4 / 10)  # every game together
    assert writer.written == [
        ("eval/win_rate", pytest.approx(0.4), 2048),
        ("eval/greedy/win_rate", pytest.approx(0.75), 2048),
        ("eval/y-z-w/win_rate", pytest.approx(1 / 6), 2048),
    ]
    assert evaluations.lastRate == pytest.approx(0.4) and evaluations.curve == [(2048, pytest.approx(0.4))]


def test_eval_opponents_that_share_a_label_are_refused():
    # a run's records tell its eval opponents apart by label: two alike would merge into one
    with pytest.raises(ValueError, match="these repeat"):
        EvaluationLog(Scalars(), ToySide.chaser, WIN, baseline=0.1, labels=["greedy", "greedy"])


def test_each_eval_opponent_plays_its_exact_share_of_the_eval_games_by_weight():
    flags = ["--side", "chaser", "--eval-opponents", "greedy:2", "random", "--eval-games", "12", "--eval-workers", "1"]
    evaluation, recorded = evaluationOf(configOf(*flags))
    played = evaluation.played("random", traced=False)
    assert [tally.games for tally in played.tallies] == [8, 4]  # 2/3 and 1/3 of the 12
    [(jobs, _)] = recorded.calls
    assert [(job.firstSpec, job.secondSpec, job.games) for job in jobs] == [
        ("greedy", "random", 8),
        ("random", "random", 4),
    ]


def test_runs_of_one_seed_evaluate_on_the_same_games_and_runs_of_another_on_others():
    flags = ["--side", "chaser", "--eval-opponents", "greedy", "random", "--eval-games", "10", "--eval-workers", "1"]
    first, firstPlayed = evaluationOf(configOf(*flags, "--seed", "3", "--chaser-ppo-budget", "1000"))
    second, secondPlayed = evaluationOf(configOf(*flags, "--seed", "3", "--run-label", "another"))
    other, otherPlayed = evaluationOf(configOf(*flags, "--seed", "4"))
    assert first.played("tracker", traced=False) == second.played("tracker", traced=False)  # the same records
    first.played("random", traced=False)  # another player of the run
    other.played("tracker", traced=False)
    [tracker, random], [again], [another] = (seedsOf(played) for played in (firstPlayed, secondPlayed, otherPlayed))
    assert tracker == random == again != another and len(set(tracker)) == 2  # each opponent its own games


def test_the_evaluation_workers_are_the_runs_envs_unless_set_and_reach_the_matches():
    assert configOf("--envs", "3").evaluationWorkers == 3
    config = configOf("--envs", "3", "--eval-workers", "2")
    assert config.evaluationWorkers == 2 and config.envs == 3
    evaluation, recorded = evaluationOf(config)
    evaluation.played("random", traced=False)
    assert [workers for _, workers in recorded.calls] == [2]


def test_one_opponents_games_are_split_among_all_the_evaluation_workers_in_consecutive_runs():
    config = configOf("--side", "chaser", "--eval-opponents", "greedy", "--eval-games", "10", "--eval-workers", "3")
    evaluation, recorded = evaluationOf(config)
    assert evaluation.played("random", traced=False).tallies[0].games == 10
    [(jobs, workers)] = recorded.calls
    first = evaluationSeed(config.seed, 0)
    assert workers == 3 and [(job.seed - first, job.games) for job in jobs] == [(0, 4), (4, 3), (7, 3)]
    assert chunks(2, 3) == [(0, 1), (1, 1)] and chunks(0, 3) == []  # no more matches than games


def test_an_evaluation_is_the_same_whatever_its_workers_game_by_game(tmp_path):
    # game g of an opponent is always on its seed + g, and a network samples its moves from the game's own stream:
    # split among 3 matches or played in 1, the same games, move by move, to the same winners
    network = tmp_path / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("mlp", hidden=8), {}).save(network)
    flags = ["--side", "chaser", "--eval-opponents", "greedy:2", "random", "--eval-games", "11"]
    alone, _ = evaluationOf(configOf(*flags, "--eval-workers", "1"))
    split, recorded = evaluationOf(configOf(*flags, "--eval-workers", "3"))
    one, three = alone.played(str(network), traced=True), split.played(str(network), traced=True)
    assert len(recorded.calls[0][0]) == 6  # 3 matches an opponent
    assert one.tallies == three.tallies
    oneTrace, threeTrace = present(one.trace("eval-0")), present(three.trace("eval-0"))
    assert oneTrace.games == threeTrace.games and oneTrace.decisions == threeTrace.decisions


def evaluated(rates: list[float], patience: int, games: int = 400) -> Patience:
    """A patience that saw evaluations of these rates, 50,000 decisions apart, `games` games each."""
    seen = Patience(patience)
    for k, rate in enumerate(rates):
        seen.observe(50_000 * k, WinRecord(rate * games, games))
    return seen


def test_patience_stops_a_run_whose_evaluations_gain_nothing_beyond_noise():
    stalled = evaluated([0.40, 0.42, 0.39], patience=2)  # within noise of the best (about 0.035 on 400 games)
    assert stalled.exhausted
    assert stalled.stopReason(150_000) == (
        "no progress since 0 decisions: 2 evaluations in a row without a gain beyond noise"
    )
    assert not evaluated([0.40, 0.42], patience=2).exhausted  # one evaluation without a gain: on


def test_patience_keeps_a_run_whose_evaluations_gain():
    climbing = evaluated([0.30, 0.40, 0.41, 0.50, 0.49], patience=2)
    assert not climbing.exhausted and climbing.gainedAt == 150_000
    assert climbing.stopReason(200_000) == "budget spent (200,000 decisions)"


def test_patience_lets_slow_steady_progress_add_up_against_the_last_gain():
    # 4 points an evaluation, each within noise of the one before (about 0.07 on 400 games): against the highest
    # rate seen it would stop at 0.48; against the last gain (0.40) the 0.48 clears it
    steady = evaluated([0.40, 0.44, 0.48], patience=2)
    assert not steady.exhausted and steady.gainedAt == 100_000


def test_patience_measures_against_the_last_gain_not_the_last_evaluation():
    # a gain to 0.48, then a fall and a return to it: neither beats 0.48
    assert evaluated([0.40, 0.48, 0.30, 0.47], patience=2).exhausted


def test_a_patience_of_zero_trains_the_whole_budget():
    assert not evaluated([0.5] * 10, patience=0).exhausted


def test_the_eval_games_are_shared_by_weight_in_whole_games():
    assert gameShares(300, [1, 1, 1, 1]) == [75, 75, 75, 75]
    assert gameShares(10, [1, 1, 1]) == [4, 3, 3] and gameShares(10, [3, 1]) == [8, 2]  # remainders round up


# ---------- whole runs ----------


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
    # the whole ppo run's wiring: PPO, the worker envs, evaluation, TensorBoard, checkpoints
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.runner,
        runLabel="smoke",
        episode="short",
        fixedSeed=3,
        seed=0,
        envs=1,
        evalGames=2,
        network=NetworkSpec.of("mlp", hidden=8),
        schedule=PPOSchedule(budget=2048, evalEvery=2048, patience=0),
    )
    request = TrainRequest(game=GAME, config=config)
    result = train.run(request)
    assert result.run.startswith("smoke-runner-vs-random-mlp-short-fixed3-")
    assert result.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (result.best, result.last):
        assert makePolicy(ToySide.runner, str(path)).side == ToySide.runner  # both load and play the runner
    assert 0.0 <= result.lastRate <= 1.0 and 0.0 <= result.randomRate <= 1.0
    assert result.stopped == "budget spent (2,048 decisions)"
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    assert len(events.Scalars("eval/win_rate")) >= 2
    meta = Checkpoint.load(result.last).meta
    assert meta["run"] == result.run and meta["win_rate"] == result.lastRate and meta["metric"] == "win"
    assert meta["config"] == config.record() and meta["decisions"] >= 2048 and meta["stopped"] == result.stopped


@pytest.mark.slow
def test_a_ppo_run_stops_once_its_evaluations_gain_nothing(tmp_path, monkeypatch):
    # a frozen-looking run: a learning rate of 0 never changes the network, so its evaluations only
    # vary by chance, and a patience of 1 ends it at its second evaluation, long before its budget
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.runner,
        episode="short",
        envs=1,
        evalGames=40,
        seed=1,
        network=NetworkSpec.of("mlp", hidden=8),
        ppo=PPOConfig(learningRate=0.0, collectSteps=256, buffer=256),
        schedule=PPOSchedule(budget=256 * 20, evalEvery=256, patience=1),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    assert len(result.curve) < 21 and result.stopped.startswith("no progress since")


@pytest.mark.slow
def test_a_run_with_auxiliary_heads_teaches_them_and_the_guard_holds_the_policy(tmp_path, monkeypatch):
    # the chaser's heads learn where home is (which only its critic reads), logged next to PPO's losses
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.chaser,
        trainingOpponents=(WeightedOpponent("greedy"),),
        episode="full",
        envs=1,
        seed=0,
        evalGames=2,
        network=NetworkSpec.of("gnn", hidden=16, layers=1, auxiliary=True),
        ppo=PPOConfig(collectSteps=512, buffer=512, batchSize=64),
        schedule=PPOSchedule(budget=4096, evalEvery=4096, patience=0),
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
        envs=1,
        evalGames=4,
        seed=0,
        start=str(start),
        evalOpponents=(WeightedOpponent("random"), WeightedOpponent("greedy")),
        schedule=PPOSchedule(budget=0, evalEvery=0, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    assert [decisions for decisions, _ in result.curve] == [0]  # the evaluation of the start network, only
    [evaluation] = result.evaluations  # each eval opponent's record apart
    assert {label: record.games for label, record in evaluation.opponents.items()} == {"random": 2, "greedy": 2}
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert {"eval/win_rate", "eval/random/win_rate", "eval/greedy/win_rate"} <= set(events.Tags()["scalars"])
    before, after = Checkpoint.load(start), Checkpoint.load(result.last)
    assert all(torch.equal(before.actor[k], after.actor[k]) for k in before.actor)
    assert all(torch.equal(before.critic[k], after.critic[k]) for k in before.critic)
    assert Checkpoint.load(result.last).meta["decisions"] == 0


@pytest.mark.slow
def test_a_ppo_run_checkpoints_and_traces_every_evaluation_and_plays_them_the_same_without_telemetry(
    tmp_path, monkeypatch
):
    # telemetry only reads: the same seed, the same evaluations with it on or off; on, each evaluation's games are
    # traced, the learner named by the evaluation's checkpoint, which every run saves
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.runner,
        runLabel="traced",
        trainingOpponents=(WeightedOpponent("greedy"),),
        evalOpponents=(WeightedOpponent("greedy"), WeightedOpponent("random")),
        episode="full",
        envs=2,
        evalGames=12,
        seed=5,
        network=NetworkSpec.of("mlp", hidden=8),
        ppo=PPOConfig(collectSteps=256, buffer=256),
        schedule=PPOSchedule(budget=512, evalEvery=256, patience=0),
    )
    traced = train.run(TrainRequest(game=GAME, config=config))
    untraced = train.run(TrainRequest(game=GAME, config=replace(config, telemetry=False, runLabel="untraced")))
    assert traced.evaluations == untraced.evaluations and len(traced.evaluations) == 3
    folder = traced.last.parent
    for evaluation in traced.evaluations:
        checkpoint = folder / "evaluations" / f"{evaluation.decisions}.pt"
        trace = readTrace(folder / "traces" / f"eval-{evaluation.decisions}")
        assert trace.name == f"eval-{evaluation.decisions}" and len(trace.games) == evaluation.total.games
        assert sum(game.winner == "runner" for game in trace.games) == evaluation.total.wins
        assert {game.players["runner"] for game in trace.games} == {str(checkpoint)}
        assert {game.players["chaser"] for game in trace.games} == {"greedy", "random"}
        assert {d.game for d in trace.decisions} == {game.game for game in trace.games}
    lastMeta = Checkpoint.load(traced.last).meta
    lastMeta.pop("stopped")  # what only the run's end knows
    assert Checkpoint.load(folder / "evaluations" / f"{traced.curve[-1][0]}.pt").meta == lastMeta
    assert sorted(path.name for path in (untraced.last.parent / "evaluations").iterdir()) == [
        "0.pt",
        "256.pt",
        "512.pt",
    ]
    assert not (untraced.last.parent / "traces").exists()


def test_an_imitate_run_copies_its_teacher_and_is_evaluated_before_its_rounds_and_after_each(tmp_path, monkeypatch):
    # the same run definition as a PPO run's, by the other objective: the runner copies its greedy bot
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    file = runConfig(
        tmp_path,
        'objective = "imitate"\nopponent = "random"\neval-games = 6\nenvs = 1\nseed = 3\nrun-label = "copy"\n'
        '[runner.imitate]\nteacher = "greedy"\npatience = 1\n[runner.actor]\nhidden = 16\nlayers = 1\n',
    )
    config = train.configOf(GAME, parseArgs(GAME, ["--config", str(file)]))
    result = train.run(TrainRequest(game=GAME, config=config))
    assert result.run.startswith("copy-runner-vs-random-gnn1-full-imitate-")
    rounds = len(result.curve) - 1  # the start network's evaluation, then each round's
    assert [decisions for decisions, _ in result.curve] == [300 * n for n in range(rounds + 1)]  # Game.warmUp's
    assert result.teacherRate is not None and 0.0 <= result.teacherRate <= 1.0
    assert result.agreement is not None and result.agreement > 0.3
    assert result.stopped.startswith("no progress since ") and result.stopped.endswith(
        ": 1 evaluations in a row without a gain beyond noise"
    )
    assert result.bestRate == max(rate for _, rate in result.curve)
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert {"eval/win_rate", "eval/random/win_rate", "eval/teacher_win_rate", "eval/random_win_rate"} <= set(
        events.Tags()["scalars"]
    )
    meta = Checkpoint.load(result.last).meta
    assert meta["rounds"] == rounds and meta["win_rate"] == result.lastRate and meta["config"] == config.record()
    assert makePolicy(ToySide.runner, str(result.best)).side == ToySide.runner
    # as a PPO run: a checkpoint and (telemetry on) a trace per evaluation, its learner named by that checkpoint
    folder = result.last.parent
    for decisions, rate in result.curve:
        checkpoint = folder / "evaluations" / f"{decisions}.pt"
        assert Checkpoint.load(checkpoint).meta["win_rate"] == rate
        trace = readTrace(folder / "traces" / f"eval-{decisions}")
        assert len(trace.games) == 6 and sum(game.winner == "runner" for game in trace.games) == rate * 6
        assert {game.players["runner"] for game in trace.games} == {str(checkpoint)}
        assert {game.players["chaser"] for game in trace.games} == {"random"}
    teacher = readTrace(folder / "traces" / "teacher")  # the teacher's games, on the evaluations' seeds
    assert {game.players["runner"] for game in teacher.games} == {"greedy"}
    assert [game.seed for game in teacher.games] == [game.seed for game in trace.games]
    assert sum(game.winner == "runner" for game in teacher.games) == result.teacherRate * 6


def test_an_imitate_run_copies_whole_games():
    config = TrainConfig(
        side=ToySide.runner, objective=Objective.imitate, episode="short", imitate=ImitateConfig(teacher="greedy")
    )
    with pytest.raises(ValueError, match="copies whole games"):
        train.run(TrainRequest(game=GAME, config=config))


def opponentsGames(recorded: RecordedMatches) -> list[list[tuple[str, int, int, str | None]]]:
    """Each call's matches of a runner's run: each eval opponent's spec, games, first seed and episode."""
    return [[(job.secondSpec, job.games, job.seed, job.episode) for job in jobs] for jobs, _ in recorded.calls]


@pytest.mark.slow
def test_a_ppo_run_and_an_imitate_run_are_evaluated_on_the_same_matches(tmp_path, monkeypatch):
    # one evaluation for both objectives: an imitate run's teacher, a checkpoint, plays its evaluation games as a
    # PPO run of the same seed evaluates that checkpoint at its start, the same games to the same winners
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    network = tmp_path / "network.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {"run": "r0"}).save(network)
    shared = TrainConfig(
        side=ToySide.runner,
        evalOpponents=(WeightedOpponent("greedy", 2.0), WeightedOpponent("random")),
        episode="full",
        envs=1,
        evalGames=6,
        seed=2,
    )
    ppoMatches, imitateMatches = RecordedMatches(), RecordedMatches()
    frozen = replace(shared, start=str(network), schedule=PPOSchedule(budget=0, evalEvery=0, patience=0))
    ppo = train.run(TrainRequest(game=GAME, config=frozen, playMatches=ppoMatches))
    copy = replace(
        shared,
        objective=Objective.imitate,
        imitate=ImitateConfig(teacher=str(network), patience=1),
        network=NetworkSpec.of("mlp"),
    )
    imitate = train.run(TrainRequest(game=GAME, config=copy, playMatches=imitateMatches))
    # the random baseline and the evaluation of the start (PPO); the baseline, the teacher, the start and each
    # round (imitate, its curve)
    calls = opponentsGames(ppoMatches) + opponentsGames(imitateMatches)
    assert len(calls) == 2 + 2 + len(imitate.curve) and all(call == calls[0] for call in calls)
    assert [(spec, games) for spec, games, _, _ in calls[0]] == [("greedy", 4), ("random", 2)]
    assert imitate.teacherRate == ppo.lastRate and imitate.randomRate == ppo.randomRate
    games = readTrace(ppo.last.parent / "traces" / "eval-0").games
    taught = readTrace(imitate.last.parent / "traces" / "teacher").games
    assert [(g.seed, g.winner, g.players["chaser"]) for g in games] == [
        (g.seed, g.winner, g.players["chaser"]) for g in taught
    ]


@pytest.mark.slow
def test_a_run_on_the_games_shortest_episode_is_evaluated_on_it(tmp_path, monkeypatch):
    # a run of nights (the toy's short episode) is measured on nights, as it trains
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    recorded = RecordedMatches()
    config = TrainConfig(
        side=ToySide.runner,
        envs=1,
        evalGames=4,
        seed=0,
        network=NetworkSpec.of("mlp", hidden=8),
        schedule=PPOSchedule(budget=0, evalEvery=0, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config, playMatches=recorded))  # a PPO run: the shortest
    assert {episode for call in opponentsGames(recorded) for _, _, _, episode in call} == {"short"}
    assert {game.episode for game in readTrace(result.last.parent / "traces" / "eval-0").games} == {"short"}


def test_a_run_evaluates_on_whole_rounds_and_never_trains_much_past_its_budget():
    # PPO learns after a round's collect-steps: the spacing is whole rounds, and the budget buys whole spacings
    schedule = PPOSchedule(budget=150_000, evalEvery=50_000)
    assert schedule.epochDecisions(8192) == 6 * 8192 and schedule.epochs(8192) == 3  # 147,456 decisions
    small = PPOSchedule(budget=2048, evalEvery=1024)
    assert small.epochDecisions(2048) == 2048 and small.epochs(2048) == 1  # one round, not two
    assert PPOSchedule(budget=0, evalEvery=0).epochs(2048) == 0


def test_a_ppo_run_learns_with_an_mlp_network(tmp_path, monkeypatch):
    # the critic reads the privileged observation; flattening it must sort a batch's keys, not its values
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=ToySide.chaser,
        trainingOpponents=(WeightedOpponent("greedy"),),
        episode="full",
        envs=1,
        seed=0,
        evalGames=2,
        network=NetworkSpec.of("mlp", hidden=16),
        ppo=PPOConfig(collectSteps=256, buffer=256, batchSize=64),
        schedule=PPOSchedule(budget=256, evalEvery=256, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config, checkpoints=tmp_path / "runs"))
    assert result.last.exists() and len(result.evaluations) == 2
