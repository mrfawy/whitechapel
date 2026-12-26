"""A trained network as a policy (agents/trained_policy.py, agents/make_policy.py)."""

import pytest

from thoth import agents
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.trained_policy import TrainedPolicy
from thoth.core.observation_keys import EPISODE_END
from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES
from thoth.core.representation_names import RepresentationNames
from thoth.core.represented_side import RepresentedSide
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_board import NODES
from toychase.toy_side import ToySide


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
    env = GAME.env("full", RepresentedSide(ToySide.chaser).reads)
    env.reset(seed=4)
    env.step(env.legalActions()[0])  # the runner's first move: the chaser is to move
    path = tmp_path / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=16, layers=1, auxiliary=True), {}).save(path)
    chaser = agents.makePolicy(GAME, ToySide.chaser, str(path))
    predicted = chaser.auxiliary(env)
    assert list(predicted) == ["home"]  # the toy chaser's one target (toy/toy_graph.py)
    assert predicted["home"].shape == (NODES,) and predicted["home"].sum() == pytest.approx(1.0)


def test_a_network_without_heads_and_a_bot_predict_nothing(tmp_path):
    env = GAME.env("full", RepresentedSide(ToySide.chaser).reads)
    env.reset(seed=4)
    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=16), {}).save(path)
    assert agents.makePolicy(GAME, ToySide.runner, str(path)).auxiliary(env) == {}
    assert POLICIES.make(ToySide.runner, "random").auxiliary(env) == {}


def test_a_checkpoint_of_a_symmetric_game_plays_either_seat(tmp_path):
    path = tmp_path / "cross.pt"
    Checkpoint.new(TICTACTOE, TicTacToeSide.cross, NetworkSpec.of("mlp", hidden=16), {}).save(path)
    players = {seat: agents.makePolicy(TICTACTOE, seat, str(path)) for seat in TICTACTOE.sides}
    assert {seat: player.side for seat, player in players.items()} == {seat: seat for seat in TICTACTOE.sides}
    env = TICTACTOE.env("game", frozenset())
    episode = playEpisode(env, players, seed=3)  # each from its own seat's observation, legal moves only
    assert {side for side, _ in episode.actions} == set(TICTACTOE.sides)


def test_a_network_of_another_representation_plays_the_games_moves_from_its_choices(tmp_path):
    path = tmp_path / "runner.pt"
    moves = NetworkSpec.of("mlp", hidden=16, representations=RepresentationNames("moves"))
    Checkpoint.new(GAME, ToySide.runner, moves, {}).save(path)
    runner = agents.makePolicy(GAME, ToySide.runner, str(path))
    assert isinstance(runner, TrainedPolicy)
    env = GAME.env("short", frozenset())
    env.reset(seed=4)
    assert set(runner.probabilities(env)) == set(env.legalActions())  # the game's moves, not its choices
    chaser = POLICIES.make(ToySide.chaser, "random")
    episode = playEpisode(env, {ToySide.runner: runner, ToySide.chaser: chaser}, seed=4)
    assert any(side == ToySide.runner for side, _ in episode.actions)  # the env refuses illegal ones
