"""The players hardest to beat, by their worst case (hardest_to_beat.py)."""

import pytest

from packages.train.tests.league.helpers import matchesOf, transientPlayers
from thoth.train.league.hardest_to_beat import hardestToBeat
from thoth.train.league.match_totals import MatchTotals
from toychase.toy_side import ToySide


def test_the_hardest_to_beat_has_the_highest_worst_case_not_the_highest_average():
    steady, spiky = transientPlayers(ToySide.runner, 2, 1)
    chasers = transientPlayers(ToySide.chaser, 2, 10)
    totals = MatchTotals(matchesOf([steady, spiky], chasers, [[0.5, 0.5], [1.0, 0.2]]))
    scores = hardestToBeat(totals, [spiky, steady], minGames=100)
    assert [s.player.id for s in scores] == [steady.id, spiky.id]
    assert [(s.worstCase, s.average, s.opponents) for s in scores] == [
        (pytest.approx(0.5), pytest.approx(0.5), 2),
        (pytest.approx(0.2), pytest.approx(0.6), 2),
    ]


def test_a_player_that_hasnt_played_isnt_scored():
    played, unplayed = transientPlayers(ToySide.runner, 2, 1)
    chasers = transientPlayers(ToySide.chaser, 1, 10)
    totals = MatchTotals(matchesOf([played], chasers, [[0.5]]))
    assert [s.player.id for s in hardestToBeat(totals, [played, unplayed], minGames=1)] == [played.id]


def test_an_opponent_of_too_few_games_doesnt_count_in_the_worst_case():
    player = transientPlayers(ToySide.runner, 1, 1)[0]
    plenty, few = transientPlayers(ToySide.chaser, 2, 10)
    totals = MatchTotals(
        matchesOf([player], [plenty], [[0.6]], games=30) + matchesOf([player], [few], [[0.0]], games=5)
    )
    [score] = hardestToBeat(totals, [player], minGames=20)
    assert (score.worstCase, score.opponents) == (pytest.approx(0.6), 1)
    assert hardestToBeat(totals, [player], minGames=31) == []  # no opponent of enough games: not scored
