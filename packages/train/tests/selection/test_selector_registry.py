"""The kinds of selector, by name (train/selection/selector_registry.py)."""

import pytest

from packages.train.tests.selection.helpers import LambdaSelector
from whitechapel.train.selection.network_selector import NetworkSelector
from whitechapel.train.selection.selector_registry import SELECTORS
from whitechapel.train.selection.shaper_selector import ShaperSelector


def test_the_registry_finds_each_kind_by_the_name_it_registers():
    assert SELECTORS.selector("shaper") is ShaperSelector and SELECTORS.selector("network") is NetworkSelector
    assert SELECTORS.selector("gae-lambda") is LambdaSelector  # a kind registered outside the train package
    assert {"network", "shaper"} <= set(SELECTORS.names())


def test_an_unknown_kind_is_refused_naming_the_registered_ones():
    with pytest.raises(ValueError, match="no selector 'learning-rate'; the registered ones are .*network.*shaper"):
        SELECTORS.selector("learning-rate")
    with pytest.raises(ValueError, match="a selector is already registered as 'shaper'"):
        SELECTORS.register("shaper")(LambdaSelector)  # a name answers to one kind
