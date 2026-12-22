"""The league's opponent mix (train/policy_mix.py): one of several players of a
population per episode, drawn by weight, made for whichever seat is free."""

import functools
import pickle
import random
from pathlib import Path

import pytest

from packages.train.tests.league.helpers import POOLS
from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.policy import Policy
from whitechapel.core.population import populationOf
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.toy.toy import CONNECT_FOUR, GAME, RUNNERS
from whitechapel.toy.toy_env import TRAIL
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.policy_mix import PolicyMix

makePolicy = functools.partial(agents.makePolicy, GAME)
RUNNER, CHASER = (ToySide.runner,), (ToySide.chaser,)


def fixed(policy: Policy) -> FixedPolicy:
    """A drawn member, which these tests make of FixedPolicies."""
    if not isinstance(policy, FixedPolicy):
        raise TypeError(f"not a FixedPolicy: {policy}")
    return policy


def plainNetwork(folder: Path, side: ToySide) -> Path:
    """A small network with random weights, saved as a checkpoint."""
    path = folder / f"plain-{side.value}.pt"
    Checkpoint.new(GAME, populationOf(GAME, side), NetworkSpec.of(hidden=8), {"run": path.stem}).save(path)
    return path


def test_a_mix_draws_one_member_per_episode_for_the_seat_asked_and_pickles():
    mix = PolicyMix.of(makePolicy, CHASER, ["random", "tracker"], [1, 3])
    assert mix.reads == {TRAIL} and mix.weights == [0.25, 0.75] and mix.name == "mix of 2"
    rng = random.Random(0)
    assert {mix.next(ToySide.chaser, rng).name for _ in range(40)} == {"random", "tracker"}
    assert pickle.loads(pickle.dumps(mix)).weights == [0.25, 0.75]


def test_a_mix_draws_follow_the_weights_and_a_zero_weight_is_never_drawn():
    mix = PolicyMix({ToySide.runner: [FixedPolicy(ToySide.runner, i) for i in range(3)]}, [2, 3, 5])
    rng, counts = random.Random(1), [0, 0, 0]
    for _ in range(2000):
        counts[fixed(mix.next(ToySide.runner, rng)).action] += 1
    assert [c / 2000 for c in counts] == pytest.approx([0.2, 0.3, 0.5], abs=0.035)
    never = PolicyMix({ToySide.chaser: [FixedPolicy(ToySide.chaser, 0), FixedPolicy(ToySide.chaser, 1)]}, [0, 7])
    assert never.weights == [0.0, 1.0] and all(fixed(never.next(ToySide.chaser, rng)).action == 1 for _ in range(50))


def test_a_mix_is_reproducible_for_a_seed():
    def draws(seed):
        mix = PolicyMix({ToySide.runner: [FixedPolicy(ToySide.runner, i) for i in range(4)]}, [1, 1, 1, 1])
        rng = random.Random(seed)
        return [fixed(mix.next(ToySide.runner, rng)).action for _ in range(30)]

    assert draws(3) == draws(3) and draws(3) != draws(4)


def test_a_mix_rejects_bad_members_and_a_seat_it_doesnt_play():
    with pytest.raises(ValueError):
        PolicyMix({}, [])
    with pytest.raises(ValueError):
        PolicyMix({ToySide.runner: [FixedPolicy(ToySide.runner, 0)]}, [1, 2])
    with pytest.raises(ValueError, match="not chaser"):
        PolicyMix.of(makePolicy, RUNNER, ["random"], [1]).next(ToySide.chaser, random.Random(0))


def test_a_mix_reads_what_its_members_read(tmp_path):
    assert not PolicyMix.of(makePolicy, CHASER, ["random"], [1]).reads
    assert not PolicyMix.of(makePolicy, RUNNER, POOLS[RUNNERS], [1] * len(POOLS[RUNNERS])).reads
    chaser = str(plainNetwork(tmp_path, ToySide.chaser))
    runner = str(plainNetwork(tmp_path, ToySide.runner))
    assert PolicyMix.of(makePolicy, CHASER, ["random", chaser], [1, 1]).reads == {TRAIL}
    assert not PolicyMix.of(makePolicy, RUNNER, ["random", runner], [1, 1]).reads


def test_a_symmetric_populations_mix_makes_each_member_for_both_seats():
    seats = (ConnectFourSeat.red, ConnectFourSeat.yellow)
    mix = PolicyMix.of(functools.partial(agents.makePolicy, CONNECT_FOUR), seats, ["random", "greedy"], [1, 1])
    rng = random.Random(0)
    assert {mix.next(seat, rng).side for seat in seats for _ in range(10)} == set(seats)
    assert mix.next(ConnectFourSeat.yellow, rng).side == ConnectFourSeat.yellow
