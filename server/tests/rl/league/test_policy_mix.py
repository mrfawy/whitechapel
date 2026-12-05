"""The league's opponent mix (training/league/policy_mix.py): one of several
policies of a side per episode, drawn by weight."""

import functools
import pickle
import random
from pathlib import Path
from typing import cast

import pytest

import agents
from rl.policies import names
from rl.policies.game_view import GameView
from rl.reads import BELIEF
from rl.side import Side
from tests.rl.fixed_policy import FixedPolicy
from tests.rl.whitechapel import GAME
from training.league import matches
from training.league.policy_mix import PolicyMix

# the mix hands the game on to its member; a FixedPolicy never reads it
NO_GAME = cast(GameView, None)

makePolicy = functools.partial(agents.makePolicy, GAME)


def plainNetwork(folder: Path, side: Side) -> Path:
    """A small network with random weights, saved as a checkpoint (needs the train group)."""
    pytest.importorskip("torch")
    from agents.checkpoint import Checkpoint  # torch only here: the other tests here run without it
    from agents.networks import NetworkSpec

    path = folder / f"plain-{side.value}.pt"
    Checkpoint.new(GAME, side, NetworkSpec(hidden=8), {"run": path.stem}).save(path)
    return path


def test_policy_mix_draws_one_member_per_episode_and_pickles():
    mix = PolicyMix([makePolicy(Side.police, "random"), makePolicy(Side.police, "heuristic")], [1, 3])
    assert mix.side == Side.police and mix.reads == {BELIEF} and mix.weights == [0.25, 0.75]
    rng, seen = random.Random(0), set()
    for _ in range(40):
        mix.startEpisode(rng)
        seen.add(mix.current.name)
    assert seen == {"RandomPolicy", "HeuristicPolice"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]


def test_policy_mix_draws_follow_the_weights():
    members = [FixedPolicy(Side.jack, i) for i in range(3)]
    mix = PolicyMix(members, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        mix.startEpisode(rng)
        counts[mix.act(NO_GAME, rng)] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    assert [m.episodes for m in members] == counts  # only the drawn member starts an episode


def test_policy_mix_normalises_weights_and_never_draws_a_zero_weight():
    mix = PolicyMix([FixedPolicy(Side.police, 0), FixedPolicy(Side.police, 1)], [0, 7])
    assert mix.weights == [0.0, 1.0] and mix.name == "mix of 2"
    rng = random.Random(0)
    for _ in range(50):
        mix.startEpisode(rng)
        assert mix.act(NO_GAME, rng) == 1
    assert sum(PolicyMix([FixedPolicy(Side.jack, 0)] * 3, [0.1, 0.2, 0.3]).weights) == pytest.approx(1.0)


def test_policy_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix, rng = PolicyMix([FixedPolicy(Side.jack, i) for i in range(4)], [1, 1, 1, 1]), random.Random(seed)
        out = []
        for _ in range(30):
            mix.startEpisode(rng)
            out.append(mix.act(NO_GAME, rng))
        return out

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_policy_mix_rejects_bad_members():
    with pytest.raises(ValueError, match="one side"):
        PolicyMix([FixedPolicy(Side.jack, 0), FixedPolicy(Side.police, 0)], [1, 1])
    with pytest.raises(ValueError):
        PolicyMix([], [])
    with pytest.raises(ValueError):
        PolicyMix([FixedPolicy(Side.jack, 0)], [1, 2])


def test_policy_mix_reads_what_its_members_read(tmp_path):
    assert not PolicyMix([makePolicy(Side.police, "random")], [1]).reads
    assert PolicyMix([makePolicy(Side.police, "random"), makePolicy(Side.police, "heuristic")], [9, 1]).reads == {
        BELIEF
    }
    assert not PolicyMix([makePolicy(Side.jack, n) for n in names(Side.jack)], [1] * len(names(Side.jack))).reads
    police = makePolicy(Side.police, str(plainNetwork(tmp_path, Side.police)))
    jack = makePolicy(Side.jack, str(plainNetwork(tmp_path, Side.jack)))
    assert PolicyMix([makePolicy(Side.police, "random"), police], [1, 1]).reads == {BELIEF}
    assert not PolicyMix([makePolicy(Side.jack, "random"), jack], [1, 1]).reads


def test_policy_mix_plays_real_games_and_pickles(tmp_path):
    net = makePolicy(Side.police, str(plainNetwork(tmp_path, Side.police)))
    mix = PolicyMix([makePolicy(Side.police, "heuristic"), net], [1, 1])
    copy = pickle.loads(pickle.dumps(mix))
    assert copy.weights == mix.weights and [m.name for m in copy.members] == [m.name for m in mix.members]
    assert copy.reads == {BELIEF} and copy.side == Side.police
    res = matches.play(GAME, makePolicy(Side.jack, "shortest_path"), copy, games=2, seed=5)
    assert res.games == 2


def test_policy_mix_suggests_its_current_members_moves():
    mix = PolicyMix([FixedPolicy(Side.jack, 4), FixedPolicy(Side.jack, 5)], [1, 0])
    rng = random.Random(0)
    mix.startEpisode(rng)
    assert mix.topActions(NO_GAME, 3, rng) == [(4, None)]
