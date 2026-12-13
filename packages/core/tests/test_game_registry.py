"""The games by name (core/game_registry.py), from their packages' "whitechapel.games" entry points."""

import pytest

from whitechapel.core.game_registry import GAMES
from whitechapel.toy.toy_game import ToyGame


def test_a_game_is_the_name_it_registers_from_its_plugin():
    assert isinstance(GAMES.load("toy"), ToyGame)
    assert "toy" in GAMES.registeredKeys()  # the installed plugins' games (core's tests install the toy)


def test_a_wrong_name_lists_the_registered_games():
    with pytest.raises(ValueError, match="no game 'nope'; the registered ones are .*toy"):
        GAMES.load("nope")


def test_a_name_answers_to_one_game():
    with pytest.raises(ValueError, match="a game is already registered as 'toy'"):
        GAMES.register(ToyGame)
