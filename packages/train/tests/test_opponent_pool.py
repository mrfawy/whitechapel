"""What a training run plays against (train/opponent_pool.py): one opponent, or a pool drawn by weight."""

import functools

import pytest

from whitechapel import agents
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.opponent_pool import OpponentPool, shortName
from whitechapel.train.policy_mix import PolicyMix

makePolicy = functools.partial(agents.makePolicy, GAME)


def test_one_opponent_is_that_policy_and_names_the_run():
    pool = OpponentPool.of(["greedy"])
    assert pool.label == "greedy" and pool.shares() == [("greedy", 1.0)]
    policy = pool.policy(makePolicy, ToySide.chaser)
    assert not isinstance(policy, PolicyMix) and policy.side == ToySide.chaser


def test_several_opponents_are_a_mix_drawn_by_their_weights():
    pool = OpponentPool.of(["greedy", "tracker"], [3, 1])
    assert pool.label == "mix-of-2"
    assert pool.shares() == [("greedy", pytest.approx(0.75)), ("tracker", pytest.approx(0.25))]
    mix = pool.policy(makePolicy, ToySide.chaser)
    assert isinstance(mix, PolicyMix) and mix.weights == pytest.approx([0.75, 0.25])


def test_without_weights_the_opponents_share_the_episodes_equally():
    assert OpponentPool.of(["greedy", "random", "tracker"]).weights == (1.0, 1.0, 1.0)


def test_a_pool_needs_one_weight_each_and_shares_of_the_episodes():
    for specs, weights, message in (
        ([], [], "needs an opponent"),
        (["greedy", "random"], [1.0], "one weight each"),
        (["greedy", "random"], [1.0, -1.0], "none negative"),
        (["greedy", "random"], [0.0, 0.0], "not all 0"),
    ):
        with pytest.raises(ValueError, match=message):
            OpponentPool(tuple(specs), tuple(weights))


def test_a_pool_describes_its_checkpoints_by_their_run_folder():
    pool = OpponentPool.of(["training/checkpoints/runner-run/last.pt", "greedy"], [0.6, 0.4])
    assert pool.describe() == "runner-run 60%, greedy 40%"
    assert shortName("seed.pt") == "seed" and shortName("greedy") == "greedy"
