"""The meta-game: the table of match results, its win rates and worst cases (meta_game.py)."""

import numpy as np
import pytest

from packages.train.tests.league.helpers import PENNIES_TABLE, metaGameOf, transientPlayers
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import Match
from toychase.toy_side import ToySide


def test_meta_game_aggregates_every_match_of_a_pair():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 2, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=7, metricHits=0, seed=1),
        Match(firstId=1, secondId=10, games=4, firstWins=0, metricHits=4, seed=2),
        Match(firstId=1, secondId=11, games=5, firstWins=5, metricHits=0, seed=3),
    ]
    table = MetaGame.of(runners, chasers, played)
    assert table.rows == runners and table.columns == chasers
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_meta_game_ignores_matches_of_players_outside_it():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1),
        Match(firstId=1, secondId=99, games=10, firstWins=10, metricHits=0, seed=2),
    ]  # a player of another table
    assert MetaGame.of(runners, chasers, played).wins.tolist() == [[0.3]]


def test_meta_game_needs_every_pair_to_have_played():
    runners, chasers = transientPlayers(ToySide.runner, 2, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1)]
    with pytest.raises(ValueError, match="runner-1 and chaser-0 haven't played"):
        MetaGame.of(runners, chasers, played)


def test_meta_game_win_rate_is_the_players_own_share_on_either_side():
    table = metaGameOf(PENNIES_TABLE)
    [greedyRunner, randomRunner], [randomChaser, greedyChaser] = table.rows, table.columns
    assert table.winRate(greedyRunner, randomChaser) == pytest.approx(0.9)
    assert table.winRate(randomRunner, greedyChaser) == pytest.approx(0.6)
    assert table.winRate(randomChaser, greedyRunner) == pytest.approx(0.1)  # the chaser's share: 1 - the runner's
    assert table.winRate(greedyChaser, greedyRunner) == pytest.approx(0.7)
    assert table.winRate(greedyChaser, randomRunner) == pytest.approx(0.4)


def test_meta_game_worst_case_is_the_lowest_win_rate_against_any_opponent():
    table = metaGameOf(PENNIES_TABLE)
    [greedyRunner, randomRunner], [randomChaser, greedyChaser] = table.rows, table.columns
    assert table.worstCase(greedyRunner) == pytest.approx(0.3)  # against the greedy chaser
    assert table.worstCase(randomRunner) == pytest.approx(0.2)  # against the random chaser
    assert table.worstCase(randomChaser) == pytest.approx(0.1)  # against the greedy runner
    assert table.worstCase(greedyChaser) == pytest.approx(0.4)  # against the random runner
