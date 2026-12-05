"""Naming the game a command trains (core/load_game.py)."""

import pytest

from core.load_game import loadGame
from rl.whitechapel_game import WhitechapelGame


def test_a_game_is_its_module_and_class():
    assert isinstance(loadGame("rl.whitechapel_game:WhitechapelGame"), WhitechapelGame)


@pytest.mark.parametrize("spec", ["rl.whitechapel_game", "rl.whitechapel_game:Nope", "nope.module:Game", ":Game"])
def test_a_wrong_name_says_so(spec):
    with pytest.raises(ValueError, match="game"):
        loadGame(spec)
