"""A training run's opponents (train/policy_mix.py): one of several policies
of a side per episode, drawn by weight."""

import functools
import pickle
import random
from pathlib import Path
from typing import cast

import pytest

from packages.train.tests.league.helpers import POOLS
from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.matches import matches
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.weighted_opponent import WeightedOpponent

# the mix hands the game on to its member; a FixedPolicy never reads it
NO_GAME = cast(ToyEnv, None)

makePolicy = functools.partial(agents.makePolicy, GAME)


def plainNetwork(folder: Path, side: ToySide) -> Path:
    """A small network with random weights, saved as a checkpoint."""
    path = folder / f"plain-{side.value}.pt"
    Checkpoint.new(GAME, side, NetworkSpec.of(hidden=8), {"run": path.stem}).save(path)
    return path


def test_policy_mix_draws_one_member_per_episode_and_pickles():
    mix = PolicyMix([makePolicy(ToySide.chaser, "random"), makePolicy(ToySide.chaser, "tracker")], [1, 3])
    assert mix.side == ToySide.chaser and mix.reads == {TRAIL} and mix.weights == [0.25, 0.75]
    rng, seen = random.Random(0), set()
    for _ in range(40):
        mix.startEpisode(rng)
        seen.add(mix.current.name)
    assert seen == {"random", "tracker"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]


def test_policy_mix_draws_follow_the_weights():
    members = [FixedPolicy(ToySide.runner, i) for i in range(3)]
    mix = PolicyMix(members, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.act(NO_GAME, rng)] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    assert [m.episodes for m in members] == counts  # only the drawn member starts an episode


def test_weighted_opponents_become_a_mix_of_their_specs_drawn_by_their_weights():
    mix = PolicyMix.of(GAME, ToySide.chaser, [WeightedOpponent("random", 1.0), WeightedOpponent("tracker", 3.0)])
    assert [m.name for m in mix.members] == ["random", "tracker"] and mix.weights == [0.25, 0.75]
    rng, counts = random.Random(2), [0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.drawn] += 1
        assert mix.current is mix.members[mix.drawn]
    assert [c / 2000 for c in counts] == pytest.approx([0.25, 0.75], abs=0.035)


def test_policy_mix_normalises_weights_and_never_draws_a_zero_weight():
    mix = PolicyMix([FixedPolicy(ToySide.chaser, 0), FixedPolicy(ToySide.chaser, 1)], [0, 7])
    assert mix.weights == [0.0, 1.0] and mix.name == "mix of 2"
    rng = random.Random(0)
    for _ in range(50):
        mix.startEpisode(rng)
        assert mix.act(NO_GAME, rng) == 1
    assert sum(PolicyMix([FixedPolicy(ToySide.runner, 0)] * 3, [0.1, 0.2, 0.3]).weights) == pytest.approx(1.0)


def test_policy_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix, rng = PolicyMix([FixedPolicy(ToySide.runner, i) for i in range(4)], [1, 1, 1, 1]), random.Random(seed)
        out = []
        for _ in range(30):
            mix.startEpisode(rng)
            out.append(mix.act(NO_GAME, rng))
        return out

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_policy_mix_rejects_bad_members():
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([FixedPolicy(ToySide.runner, 0), FixedPolicy(ToySide.chaser, 0)], [1, 1])
    with pytest.raises(ValueError):
        PolicyMix([], [])
    with pytest.raises(ValueError):
        PolicyMix([FixedPolicy(ToySide.runner, 0)], [1, 2])


def test_policy_mix_reads_what_its_members_read(tmp_path):
    assert not PolicyMix([makePolicy(ToySide.chaser, "random")], [1]).reads
    assert PolicyMix([makePolicy(ToySide.chaser, "random"), makePolicy(ToySide.chaser, "tracker")], [9, 1]).reads == {
        TRAIL
    }
    assert not PolicyMix(
        [makePolicy(ToySide.runner, n) for n in POOLS[ToySide.runner]], [1] * len(POOLS[ToySide.runner])
    ).reads
    chaser = makePolicy(ToySide.chaser, str(plainNetwork(tmp_path, ToySide.chaser)))
    runner = makePolicy(ToySide.runner, str(plainNetwork(tmp_path, ToySide.runner)))
    assert PolicyMix([makePolicy(ToySide.chaser, "random"), chaser], [1, 1]).reads == {TRAIL}
    assert not PolicyMix([makePolicy(ToySide.runner, "random"), runner], [1, 1]).reads


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    net = makePolicy(ToySide.chaser, str(plainNetwork(tmp_path, ToySide.chaser)))
    mix = PolicyMix([makePolicy(ToySide.chaser, "tracker"), net], [1, 1])
    copy = pickle.loads(pickle.dumps(mix))
    assert copy.weights == mix.weights and [m.name for m in copy.members] == [m.name for m in mix.members]
    assert copy.reads == {TRAIL} and copy.side == ToySide.chaser
    res = matches.play(GAME, makePolicy(ToySide.runner, "greedy"), copy, games=2, seed=5)
    assert res.games == 2


def test_policy_mix_suggests_its_current_members_moves():
    mix = PolicyMix([FixedPolicy(ToySide.runner, 4), FixedPolicy(ToySide.runner, 5)], [1, 0])
    rng = random.Random(0)
    mix.startEpisode(rng)
    assert mix.topActions(NO_GAME, 3, rng) == [(4, None)]
