"""What every registry shares (core/registry.py): a key taken once, and lookups
that name what is registered."""

import pytest

from whitechapel.core.registry import Registry


def test_a_registry_whose_group_no_package_names_is_empty_until_added_to():
    things = Registry[str, int]("thing", "whitechapel.nothing")
    assert things.registeredKeys() == []
    with pytest.raises(ValueError, match="no thing 'a'; the registered ones are none"):
        things.get("a")
    things.add("a", 1)
    assert (things.get("a"), things.registeredKeys()) == (1, ["a"])
    with pytest.raises(ValueError, match="a thing is already registered as 'a'"):
        things.add("a", 2)
