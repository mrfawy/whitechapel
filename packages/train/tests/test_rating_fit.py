"""The framework's one rating (train/rating_fit.py): Bradley-Terry on Elo's
scale, from every pair's record, whatever names the agents."""

import math

import pytest

from thoth.train.rating_fit import ELO, RatingFit
from thoth.train.win_record import WinRecord


def test_the_pinned_agent_is_rated_0_and_the_others_by_their_odds_against_it():
    ratings = RatingFit(1, [(2, 1, WinRecord(750, 1000))]).ratings()
    assert ratings[1].value == 0.0 and ratings[1].variance == 0.0
    assert ratings[2].value == pytest.approx(ELO * math.log(3), rel=0.01)  # odds of 3 to 1


def test_an_agent_that_never_lost_is_rated_finitely_above_the_others():
    ratings = RatingFit("a", [("b", "a", WinRecord(10, 10)), ("c", "a", WinRecord(5, 10))]).ratings()
    assert math.isfinite(ratings["b"].value) and ratings["b"].value > ratings["c"].value
    assert ratings["c"].value == pytest.approx(0.0, abs=1e-6)  # even with the pinned one


def test_ratings_put_agents_that_never_met_on_one_scale_through_those_they_did():
    ratings = RatingFit(0, [(1, 0, WinRecord(80, 100)), (2, 1, WinRecord(80, 100))]).ratings()
    assert ratings[2].value > ratings[1].value > ratings[0].value


def test_no_records_rate_the_pinned_agent_alone():
    assert RatingFit("only", []).ratings().keys() == {"only"}
