"""Games by name (core/load_game.py), from the installed plugins (core/plugins.py)."""

import pytest

from whitechapel.core.load_game import GAMES, loadGame
from whitechapel.toy.toy_game import ToyGame


def test_a_game_is_the_name_it_registers_from_its_plugin():
    assert isinstance(loadGame("toy"), ToyGame)
    assert "toy" in GAMES.registeredKeys()  # the installed plugins' games (core's tests install the toy)


def test_a_wrong_name_lists_the_registered_games():
    with pytest.raises(ValueError, match="no game 'nope'; the registered ones are .*toy"):
        loadGame("nope")


def test_a_name_answers_to_one_game():
    with pytest.raises(ValueError, match="a game is already registered as 'toy'"):
        GAMES.register("toy")(ToyGame)
