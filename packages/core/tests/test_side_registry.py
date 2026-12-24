"""Items registered by side and name (core/side_registry.py), as the scripted
policies and the reward shapers are; the toy game's sides stand in for any game's."""

import pytest

from whitechapel.core.side_registry import SideRegistry
from whitechapel.toy.toy_side import ToySide


def things() -> SideRegistry[str]:
    registry = SideRegistry[str]("thing", "whitechapel.nothing")
    registry.addNamed(ToySide.runner, "fast", "hare")
    registry.addNamed(ToySide.runner, "slow", "tortoise")
    registry.addNamed(ToySide.chaser, "slow", "tortoise")
    return registry


def test_each_side_has_the_names_registered_for_it():
    registry = things()
    assert registry.names(ToySide.runner) == ["fast", "slow"] and registry.names(ToySide.chaser) == ["slow"]
    assert registry.lookup(ToySide.chaser, "slow") == "tortoise" and registry.nameOf("hare") == "fast"


def test_a_name_the_side_has_nothing_under_is_refused_naming_the_sides_names():
    with pytest.raises(ValueError, match="no chaser thing 'fast'; the registered ones are slow"):
        things().lookup(ToySide.chaser, "fast")


def test_one_item_answers_to_one_name():
    with pytest.raises(ValueError, match="one thing, one name"):
        things().addNamed(ToySide.chaser, "quick", "hare")
