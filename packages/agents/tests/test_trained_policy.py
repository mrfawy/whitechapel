"""A trained network as a policy (agents/trained_policy.py, agents/make_policy.py)."""

import pytest

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy_registry import POLICIES
from whitechapel.toy.toy import GAME, RUNNERS
from whitechapel.toy.toy_side import ToySide


def test_checkpoint_round_trip_plays_legal_moves(tmp_path):
    env = GAME.env("short", frozenset())
    path = tmp_path / "run" / "best.pt"
    spec = NetworkSpec.of("mlp", hidden=32)
    Checkpoint.new(GAME, RUNNERS, spec, {"run": "test", "win_rate": 0.5}).save(path)

    loaded = Checkpoint.load(path)
    assert loaded.population == "player.runner" and loaded.meta["win_rate"] == 0.5
    runner = agents.makePolicy(GAME, ToySide.runner, str(path), greedy=True)
    assert isinstance(runner, TrainedPolicy) and not runner.reads
    with pytest.raises(ValueError, match="doesn't play chaser"):
        agents.makePolicy(GAME, ToySide.chaser, str(path))
    chaser = POLICIES.make(ToySide.chaser, "random")
    episode = playEpisode(env, {ToySide.runner: runner, ToySide.chaser: chaser}, seed=4)  # the env refuses illegal ones
    assert episode.actions and env.infos[ToySide.runner][EPISODE_END].winner in ToySide
