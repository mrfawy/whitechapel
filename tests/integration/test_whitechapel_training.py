"""Whitechapel with the trainer: the repo's config files, which name the game,
and one short training run of it (the trainer's own tests run on the toy game,
packages/train/tests/)."""

import functools
from pathlib import Path

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from whitechapel.agents import makePolicy
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.population import populationOf
from whitechapel.core.testing.present import present
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.train import paths, showdown, train
from whitechapel.train.network_select.__main__ import configOf as networkSelectConfigOf
from whitechapel.train.network_select.__main__ import parseArgs as networkSelectArgs
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest

GAME = WhitechapelGame()
GAME_OPTION = ["--game", "whitechapel"]
JACKS, POLICE = populationOf(GAME, Side.jack), populationOf(GAME, Side.police)
CONFIG = Path(__file__).resolve().parents[2] / "packages" / "train" / "config"  # the trainer's config files


def config(name: str) -> str:
    return str(CONFIG / name)


def test_the_repos_train_config_is_a_train_config_and_a_typed_flag_wins():
    def configOf(*flags: str) -> TrainConfig:
        return train.configOf(GAME, train.parseArgs(GAME, [*GAME_OPTION, *flags]))

    assert configOf("--config", config("train.toml")).opponentLabel == "heuristic"
    assert configOf("--config", config("train.toml"), "--opponent", "evasive").opponentLabel == "evasive"
    assert train.parseArgs(GAME, ["--config", config("train.toml")]).game == GAME_OPTION[1]  # the file names the game


def test_the_repos_showdown_config_names_leagues_and_none_is_an_error():
    args = showdown.parseArgs([*GAME_OPTION, "--config", config("showdown.toml")])
    assert args.leagues and args.games > 0
    with pytest.raises(SystemExit):
        showdown.parseArgs(GAME_OPTION)


def test_the_repos_network_select_config_is_a_selection():
    loaded = networkSelectConfigOf(
        GAME, networkSelectArgs(GAME, [*GAME_OPTION, "--config", config("network_select.toml")])
    )
    assert len(loaded.of(JACKS)) == len(loaded.of(POLICE)) == 4
    assert "gnn2x64h64" in [c.network.name for c in loaded.of(POLICE)]
    settings = (loaded.games, loaded.epsilon, loaded.finalists, loaded.dropAfter, loaded.stableRounds)
    assert settings == (100, 0.2, 2, 2, 2)
    assert all(loaded.roles[players.name].teacher and loaded.roles[players.name].pool for players in (JACKS, POLICE))
    # srv's memory: one run at a time, since two 256-wide police learners ran it out
    assert (loaded.parallel, loaded.envs) == (1, 4)


@pytest.mark.slow
def test_a_short_whitechapel_run_trains_evaluates_and_saves_its_networks(tmp_path: Path, monkeypatch):
    # the whole run() wiring on the real game: PPO, the worker envs, evaluation, TensorBoard, checkpoints
    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(
        population=JACKS,
        opponentLabel="random",
        episode="night",
        fixedSeed=3,
        fullBudget=True,
        decisions=2048,
        epoch=2048,
        envs=1,
        evalEpisodes=2,
        network=NetworkSpec.of("mlp", hidden=8),
    )
    opponents = PolicyMix.of(functools.partial(makePolicy, GAME), POLICE.seats, ["random"], [1.0])
    request = TrainRequest(game=GAME, config=config, opponents=opponents, runPrefix="smoke")
    result = train.run(request)
    assert result.run.startswith("smoke-player.jack-vs-random-mlp-night-fixed3-")
    evaluation = present(result.evaluation)
    assert evaluation.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (evaluation.best, result.last):
        assert makePolicy(GAME, Side.jack, str(path)).side == Side.jack  # both load and play Jack
    assert 0.0 <= evaluation.lastRate <= 1.0 and evaluation.randomRate == 0.0  # a random Jack never escapes
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    meta = Checkpoint.load(result.last).meta
    assert meta["run"] == result.run and meta["win_rate"] == evaluation.lastRate and meta["metric"] == "win"
    assert meta["config"] == config.record() and meta["decisions"] >= 2048
