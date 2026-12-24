"""A trained network as a policy (agents/trained_policy.py, agents/make_policy.py)."""

import pytest

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy_registry import POLICIES
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_board import NODES
from whitechapel.toy.toy_side import ToySide


def test_checkpoint_round_trip_plays_legal_moves(tmp_path):
    env = GAME.env("short", frozenset())
    path = tmp_path / "run" / "best.pt"
    spec = NetworkSpec.of("mlp", hidden=32)
    Checkpoint.new(GAME, ToySide.runner, spec, {"run": "test", "win_rate": 0.5}).save(path)

    loaded = Checkpoint.load(path)
    assert loaded.side == "runner" and loaded.meta["win_rate"] == 0.5
    runner = agents.makePolicy(GAME, ToySide.runner, str(path), greedy=True)
    assert isinstance(runner, TrainedPolicy) and not runner.reads
    with pytest.raises(ValueError, match="plays runner"):
        agents.makePolicy(GAME, ToySide.chaser, str(path))
    chaser = POLICIES.make(ToySide.chaser, "random")
    episode = playEpisode(env, {ToySide.runner: runner, ToySide.chaser: chaser}, seed=4)  # the env refuses illegal ones
    assert episode.actions and env.infos[ToySide.runner][EPISODE_END].winner in ToySide


def test_a_network_with_auxiliary_heads_predicts_each_target_as_a_distribution(tmp_path):
    env = GAME.env("full", GAME.observationReads(ToySide.chaser))
    env.reset(seed=4)
    env.step(env.legalActions()[0])  # the runner's first move: the chaser is to move
    path = tmp_path / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=16, layers=1, auxiliary=True), {}).save(path)
    chaser = agents.makePolicy(GAME, ToySide.chaser, str(path))
    predicted = chaser.auxiliary(env)
    assert list(predicted) == ["home"]  # the toy chaser's one target (toy/toy_graph.py)
    assert predicted["home"].shape == (NODES,) and predicted["home"].sum() == pytest.approx(1.0)


def test_a_network_without_heads_and_a_bot_predict_nothing(tmp_path):
    env = GAME.env("full", GAME.observationReads(ToySide.chaser))
    env.reset(seed=4)
    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=16), {}).save(path)
    assert agents.makePolicy(GAME, ToySide.runner, str(path)).auxiliary(env) == {}
    assert POLICIES.make(ToySide.runner, "random").auxiliary(env) == {}
