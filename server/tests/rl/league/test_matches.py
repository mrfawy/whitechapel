"""Evaluation matches (matches.py) and the checkpoint paths the league records."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.paths import SERVER, portable
from rl.policies import make
from rl.side import Side
from training.league import matches


def test_matches_are_reproducible():
    a = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    b = matches.play(make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    assert a == b and a.games == 3 and 0 <= a.jackWins <= 3


def test_checkpoint_paths_inside_server_are_recorded_relative(tmp_path):
    inside = SERVER / "training" / "checkpoints" / "run" / "best.pt"
    assert portable(inside) == "training/checkpoints/run/best.pt"
    assert portable(tmp_path / "x.pt") == str(tmp_path / "x.pt")  # outside server/: unchanged


def test_a_pairing_always_gets_the_same_seed():
    # the formula decides which games every pair of league players has played: never change it
    assert matches.matchSeed(1, 2) == 101_002 and matches.matchSeed(7, 31) == 107_031


def test_a_match_is_a_jack_against_the_police():
    with pytest.raises(ValueError, match="a Jack against the police"):
        matches.play(make(Side.police, "random"), make(Side.jack, "random"), games=1, seed=1)
