"""The payoff table: the match results between the two populations (payoff_table.py)."""

import math

import numpy as np
import pytest

from packages.train.tests.league.helpers import transientPlayers
from thoth.train.league.models import Match
from thoth.train.league.payoff_table import PayoffTable
from toychase.toy_side import ToySide


def test_the_table_aggregates_every_match_of_a_pair():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 2, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=7, metricHits=0, seed=1),
        Match(firstId=1, secondId=10, games=4, firstWins=0, metricHits=4, seed=2),
        Match(firstId=1, secondId=11, games=5, firstWins=5, metricHits=0, seed=3),
    ]
    table = PayoffTable.of(runners, chasers, played)
    assert table.rows == runners and table.columns == chasers
    assert table.wins == pytest.approx(np.array([[7 / 14, 1.0]]))


def test_the_table_ignores_matches_of_players_outside_it():
    runners, chasers = transientPlayers(ToySide.runner, 1, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [
        Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1),
        Match(firstId=1, secondId=99, games=10, firstWins=10, metricHits=0, seed=2),
    ]  # a player of another table
    assert PayoffTable.of(runners, chasers, played).wins.tolist() == [[0.3]]


def test_a_pair_that_never_met_is_an_empty_cell():
    runners, chasers = transientPlayers(ToySide.runner, 2, 1), transientPlayers(ToySide.chaser, 1, 10)
    played = [Match(firstId=1, secondId=10, games=10, firstWins=3, metricHits=0, seed=1)]
    table = PayoffTable.of(runners, chasers, played)
    assert table.wins[0, 0] == pytest.approx(0.3)
    assert math.isnan(table.wins[1, 0])
