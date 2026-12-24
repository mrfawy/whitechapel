"""Whitechapel with the trainer: the repo's config files, which name the game,
and one short training run of it (the trainer's own tests run on the toy game,
packages/train/tests/)."""

from dataclasses import replace
from pathlib import Path

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.train import paths, showdown, train
from whitechapel.train.network_select.__main__ import configOf as networkSelectConfigOf
from whitechapel.train.network_select.__main__ import parseArgs as networkSelectArgs
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.weighted_opponent import WeightedOpponent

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


def test_the_police_shapers_experiments_runs_differ_in_their_shaper_alone():
    def configOf(name: str) -> TrainConfig:
        file = CONFIG / "experiments" / "police-shapers" / f"{name}.toml"
        return train.configOf(GAME, train.parseArgs(GAME, ["--config", str(file)]))

    runs = {name: configOf(name) for name in ("none", "route", "block", "intercept", "none-seed1")}
    shapers = {"none": "none", "route": "route", "block": "block", "intercept": "intercept", "none-seed1": "none"}
    assert {name: run.rewards for name, run in runs.items()} == {
        name: RewardConfig(policeShaper=shaper) for name, shaper in shapers.items()
    }
    assert {name: run.runLabel for name, run in runs.items()} == {name: f"police-shapers-{name}" for name in runs}
    baseline = runs["none"]
    assert (baseline.seed, runs["none-seed1"].seed) == (0, 1)
    for run in runs.values():  # the same run but for its shaper, its label and its seed
        assert replace(run, rewards=baseline.rewards, runLabel=baseline.runLabel, seed=baseline.seed) == baseline
    assert baseline.side == Side.police and baseline.trainingOpponents == (
        WeightedOpponent("training/leagues/fast4/deploy/jack.pt"),
    )
    assert [o.label for o in baseline.evaluated] == [
        "fast4-deploy-jack",
        "fast3-deploy-jack",
        "fast1-deploy-jack",
        "evasive",
    ]


def test_the_repos_showdown_config_names_leagues_and_none_is_an_error():
    args = showdown.parseArgs([*GAME_OPTION, "--config", config("showdown.toml")])
    assert args.leagues and args.games > 0
    with pytest.raises(SystemExit):
        showdown.parseArgs(GAME_OPTION)


def test_the_repos_network_select_config_is_a_selection():
    loaded = networkSelectConfigOf(
        GAME, networkSelectArgs(GAME, [*GAME_OPTION, "--config", config("network_select.toml")])
    )
    assert len(loaded.of(Side.jack)) == len(loaded.of(Side.police)) == 4
    assert "gnn2x64h64" in [c.network.name for c in loaded.of(Side.police)]
    settings = (loaded.games, loaded.epsilon, loaded.finalists, loaded.dropAfter, loaded.stableRounds)
    assert settings == (100, 0.2, 2, 2, 2)
    assert all(loaded.roles[side.value].teacher and loaded.roles[side.value].pool for side in GAME.sides)
    # srv's memory: one run at a time, since two 256-wide police learners ran it out
    assert (loaded.parallel, loaded.envs) == (1, 4)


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
        fullBudget=True,
        decisions=2048,
        epoch=2048,
        envs=1,
        evalEpisodes=2,
        network=NetworkSpec.of("mlp", hidden=8),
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
        fullBudget=True,
        decisions=512,
        epoch=512,
        envs=1,
        evalEpisodes=1,
        network=NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True),
        ppo=PPOConfig(collectSteps=256, buffer=256, batchSize=64),
    )
    result = train.run(TrainRequest(game=GAME, config=config))
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert len(events.Scalars("update/auxiliary/jack_spot/loss")) == 2  # one an update
    assert all(e.value < 0.05 for e in events.Scalars("update/auxiliary/kl"))
    saved = Checkpoint.load(result.last)
    assert saved.network == config.network and any(key.startswith("auxiliaryHeads.jack_spot.") for key in saved.actor)
    assert makePolicy(GAME, Side.police, str(result.last)).side == Side.police  # it plays, its heads unused
