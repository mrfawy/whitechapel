"""A game's scripted policies (core/scripted_policy.py), named as they are registered
(core/policy_registry.py); the toy game's bots stand in for any game's."""

import random
from typing import Any, cast

import pytest

from whitechapel.core.policy_registry import registeredPolicy, registerPolicy
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.toy.greedy_bot import GreedyBot
from whitechapel.toy.toy_side import ToySide


def test_a_scripted_policy_is_named_as_it_is_registered():
    greedy = registeredPolicy(ToySide.runner, "greedy")
    assert (greedy.name, greedy.label, repr(greedy)) == ("greedy", "greedy", "greedy(runner)")
    assert FixedPolicy(ToySide.chaser, 0).name == "FixedPolicy"  # a test's own rules, not registered


def test_one_policy_class_answers_to_one_name():
    with pytest.raises(ValueError, match="one policy, one name"):
        registerPolicy(ToySide.chaser, "eager")(GreedyBot)
    assert registeredPolicy(ToySide.chaser, "greedy").side == ToySide.chaser  # the registry is unchanged


def test_a_scripted_policy_suggests_its_one_action_without_a_probability():
    fixed = FixedPolicy(ToySide.runner, 3)
    assert fixed.topActions(cast(Any, None), k=5, rng=random.Random(0)) == [(3, None)]  # it reads no env
