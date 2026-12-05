"""Evaluation matches (matches.py) and the checkpoint paths the league records."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from agents.paths import SERVER, portable
from core.metrics import WIN
from rl.policies import make
from rl.side import Side
from rl.whitechapel_game import ARREST, WhitechapelGame
from training.league import matches
from training.league.match_job import MatchJob

GAME = WhitechapelGame()


def test_matches_are_reproducible():
    a = matches.play(GAME, make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    b = matches.play(GAME, make(Side.jack, "shortest_path"), make(Side.police, "random"), games=3, seed=7)
    assert a == b and a.games == 3 and 0 <= a.winsOf(Side.jack) <= 3
    assert a.winsOf(Side.jack) + a.winsOf(Side.police) == 3 and a.hits.get(ARREST, 0) <= a.winsOf(Side.police)
    assert a.rate(WIN, Side.jack) == a.winsOf(Side.jack) / 3


def test_checkpoint_paths_inside_server_are_recorded_relative(tmp_path):
    inside = SERVER / "training" / "checkpoints" / "run" / "best.pt"
    assert portable(inside) == "training/checkpoints/run/best.pt"
    assert portable(tmp_path / "x.pt") == str(tmp_path / "x.pt")  # outside server/: unchanged


def test_a_pairing_always_gets_the_same_seed():
    # the formula decides which games every pair of league players has played: never change it
    assert matches.matchSeed(1, 2) == 101_002 and matches.matchSeed(7, 31) == 107_031


def test_a_match_is_the_games_first_side_against_its_second():
    with pytest.raises(ValueError, match="a match is jack against police"):
        matches.play(GAME, make(Side.police, "random"), make(Side.jack, "random"), games=1, seed=1)


def test_matches_in_worker_processes_give_the_same_results_as_one_by_one():
    jobs = [
        MatchJob("shortest_path", "random", games=2, seed=7),
        MatchJob("evasive", "heuristic", games=2, seed=9),
        MatchJob("wander", "random", games=1, seed=11),
    ]
    oneByOne = dict(matches.playJobs(GAME, jobs, workers=1))
    parallel = dict(matches.playJobs(GAME, jobs, workers=3))
    assert parallel == oneByOne and set(parallel) == set(jobs)
    expected = matches.play(GAME, make(Side.jack, "shortest_path"), make(Side.police, "random"), 2, 7)
    assert oneByOne[jobs[0]] == expected


def test_a_probe_has_its_own_seeds():
    assert matches.probeSeed(3, 12) == 50_030_012 != matches.matchSeed(3, 12)
