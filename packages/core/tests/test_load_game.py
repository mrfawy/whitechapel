"""Naming the game a command trains (core/load_game.py)."""

import pytest

from whitechapel.core.load_game import loadGame
from whitechapel.toy.toy_game import ToyGame


def test_a_game_is_the_name_its_package_registers():
    assert isinstance(loadGame("toy"), ToyGame)


def test_a_game_is_its_module_and_class():
    assert isinstance(loadGame("whitechapel.toy.toy_game:ToyGame"), ToyGame)


@pytest.mark.parametrize(
    "spec", ["nope", "whitechapel.toy.toy_game:Nope", "nope.module:Game", ":Game", "whitechapel.toy.toy_game"]
)
def test_a_wrong_name_says_so(spec):
    with pytest.raises(ValueError, match="game"):
        loadGame(spec)
