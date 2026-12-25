"""Whitechapel with the trainer: the repo's config files, which name the game,
and one short training run of it (the trainer's own tests run on the toy game,
packages/train/tests/)."""

from dataclasses import replace
from pathlib import Path

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from thoth.agents import makePolicy
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.config_arguments import parseWithConfig
from thoth.core.testing.present import present
from thoth.train import paths, train
from thoth.train.league import __main__ as league
from thoth.train.objective import Objective
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.selection import __main__ as selection
from thoth.train.selection.selector import Selector
from thoth.train.train_config import TrainConfig
from thoth.train.train_request import TrainRequest
from thoth.train.weighted_opponent import WeightedOpponent
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame

GAME = WhitechapelGame()
GAME_OPTION = ["--game", "whitechapel"]
CONFIG = Path(__file__).resolve().parents[2] / "packages" / "train" / "config"  # the trainer's config files


def config(name: str) -> str:
    return str(CONFIG / name)


def test_the_repos_train_config_is_a_train_config_and_a_typed_flag_wins():
    def configOf(*flags: str) -> TrainConfig:
        return train.configOf(GAME, train.parseArgs(GAME, [*GAME_OPTION, *flags]))

    assert configOf("--config", config("train.toml")).trainingOpponents == (WeightedOpponent("heuristic"),)
    evasive = configOf("--config", config("train.toml"), "--opponent", "evasive")
    assert evasive.trainingOpponents == (WeightedOpponent("evasive"),)
    assert train.parseArgs(GAME, ["--config", config("train.toml")]).game == GAME_OPTION[1]  # the file names the game


def test_the_repos_warm_up_is_an_imitate_run_of_the_police_copying_the_cheater_into_a_new_network():
    warmUp = train.configOf(GAME, train.parseArgs(GAME, ["--config", config("warm-up.toml")]))
    assert (warmUp.side, warmUp.objective, warmUp.runLabel, warmUp.episode) == (
        Side.police,
        Objective.imitate,
        "warm-up",
        "game",
    )
    assert (warmUp.imitate.teacher, warmUp.imitate.maxRounds) == ("cheater", 4)
    assert warmUp.trainingOpponents == (
        WeightedOpponent("training/leagues/fast4/deploy/jack.pt"),
        WeightedOpponent("training/leagues/fast3/deploy/jack.pt"),
    )
    assert warmUp.start is None and warmUp.network == NetworkSpec.of("gnn", layers=2, hidden=128, headWidth=128)
    assert warmUp.evalGames == 200


def selectionOf(name: str) -> Selector:
    return selection.selectorOf(GAME, selection.parseArgs(GAME, ["--config", config(f"selections/{name}.toml")]))


def test_the_repos_shaper_selection_runs_one_run_per_shaper_differing_in_its_shaper_alone():
    shapers = selectionOf("police-shapers-1")
    names = ("none", "pursuit", "formation")
    assert (shapers.keys.selector, shapers.keys.name, shapers.labels, shapers.keys.baseline) == (
        "shaper",
        "police-shapers-1",
        names,
        "none",
    )
    runs = {candidate.label: candidate.run for candidate in shapers.candidates}
    assert {name: run.rewards for name, run in runs.items()} == {
        name: RewardConfig(policeShaper=name) for name in names
    }
    assert {name: run.runLabel for name, run in runs.items()} == {name: f"police-shapers-1-{name}" for name in names}
    assert all(candidate.preparation is None for candidate in shapers.candidates)
    baseline = runs["none"]
    for run in runs.values():  # the same run, its seed too, but for its shaper and its label
        assert replace(run, rewards=baseline.rewards, runLabel=baseline.runLabel) == baseline
    assert baseline.side == Side.police and baseline.objective == Objective.ppo
    assert baseline.start == "training/leagues/fast4/base/police.pt"
    assert baseline.trainingOpponents == (WeightedOpponent("training/leagues/fast4/deploy/jack.pt"),)
    assert [o.label for o in baseline.evaluated] == [
        "fast4-deploy-jack",
        "fast3-deploy-jack",
        "fast1-deploy-jack",
        "evasive",
    ]
    assert (baseline.evalGames, baseline.envs, baseline.episode) == (300, 3, "game")
    assert baseline.schedule == PPOSchedule(budget=300_000, evalEvery=50_000)  # patience: its default
    ppo = baseline.ppo
    assert (ppo.collectSteps, ppo.buffer, ppo.gaeLambda) == (8192, 8192, 0.99)


def test_the_repos_network_selection_warms_up_every_shape_alike_then_trains_it_from_there():
    networks = selectionOf("police-networks-1")
    assert (networks.keys.selector, networks.keys.baseline) == ("network", "gnn2x64h64")
    assert networks.labels == ("gnn2x64h64", "gnn2x128h128", "gnn3x128h128")
    baseline = networks.candidates[0]
    for candidate in networks.candidates:  # the same runs but for the network and the labels
        assert candidate.run.network is not None and candidate.run.network.name == candidate.label
        assert replace(candidate.run, network=baseline.run.network, runLabel=baseline.run.runLabel) == baseline.run
        warmUp = present(candidate.preparation)
        assert (
            warmUp.objective == Objective.imitate and warmUp.runLabel == f"police-networks-1-{candidate.label}-warm-up"
        )
        assert warmUp.imitate.teacher == "training/leagues/fast4/deploy/police.pt"
    assert baseline.run.start is None and baseline.run.side == Side.police
    assert baseline.run.trainingOpponents == (WeightedOpponent("training/leagues/fast4/deploy/jack.pt"),)
    assert baseline.run.schedule == PPOSchedule(budget=150_000, evalEvery=50_000)
    assert (networks.keys.parallel, baseline.run.envs, baseline.run.evalGames) == (1, 3, 300)


def test_every_config_file_of_the_trainer_loads():
    # each command reads its own: a key renamed in the code and left behind in a file fails here
    assert train.configOf(GAME, train.parseArgs(GAME, ["--config", config("train.toml")])).side in GAME.sides
    assert all(selectionOf(file.stem).shared.side in GAME.sides for file in (CONFIG / "selections").glob("*.toml"))
    parser = league.commandParser(GAME)
    assert league.leagueConfigOf(GAME, parseWithConfig(parser, ["--config", config("league.toml")])).name == "fast5"
    assert {str(file.relative_to(CONFIG)) for file in CONFIG.rglob("*.toml")} == {
        "train.toml",
        "warm-up.toml",
        "league.toml",
        "selections/police-shapers-1.toml",
        "selections/police-networks-1.toml",
        "connect-four/train.toml",  # another game's (tests/integration/test_connect_four_training.py loads them)
        "connect-four/league.toml",
    }


@pytest.mark.slow
def test_a_short_whitechapel_run_trains_evaluates_and_saves_both_networks(tmp_path: Path, monkeypatch):
    # the whole run() wiring on the real game: PPO, the worker envs, evaluation, TensorBoard, checkpoints
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=Side.jack,
        runLabel="smoke",
        episode="night",
        fixedSeed=3,
        envs=1,
        evalGames=2,
        seed=0,
        network=NetworkSpec.of("mlp", hidden=8),
        schedule=PPOSchedule(budget=2048, evalEvery=2048, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    assert result.run.startswith("smoke-jack-vs-random-mlp-night-fixed3-")
    assert result.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (result.best, result.last):
        assert makePolicy(GAME, Side.jack, str(path)).side == Side.jack  # both load and play Jack
    assert 0.0 <= result.lastRate <= 1.0 and result.randomRate == 0.0  # a random Jack never escapes
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    meta = Checkpoint.load(result.last).meta
    assert meta["run"] == result.run and meta["win_rate"] == result.lastRate and meta["metric"] == "win"
    assert meta["config"] == config.record() and meta["decisions"] >= 2048


@pytest.mark.slow
def test_a_short_police_run_with_auxiliary_heads_trains_and_saves_them(tmp_path: Path, monkeypatch):
    # the police's heads (env/rl/graph.py: Jack's spot, on top of the belief) through the whole run
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        side=Side.police,
        episode="night",
        fixedSeed=3,
        envs=1,
        evalGames=1,
        seed=0,
        network=NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True),
        ppo=PPOConfig(collectSteps=256, buffer=256, batchSize=64),
        schedule=PPOSchedule(budget=512, evalEvery=512, patience=0),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert len(events.Scalars("update/auxiliary/jack_spot/loss")) == 2  # one an update
    assert all(e.value < 0.05 for e in events.Scalars("update/auxiliary/kl"))
    saved = Checkpoint.load(result.last)
    assert saved.network == config.network and any(key.startswith("auxiliaryHeads.jack_spot.") for key in saved.actor)
    assert makePolicy(GAME, Side.police, str(result.last)).side == Side.police  # it plays, its heads unused
