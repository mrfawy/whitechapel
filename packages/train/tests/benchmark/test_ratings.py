"""Every agent of a benchmark's table rated (train/benchmark/ratings.py):
Bradley-Terry by maximum likelihood on Elo's scale, the pinned agent at 0,
with its noise; on tables written by hand."""

import math

import pytest

from thoth.core.testing.present import present
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.ratings import Ratings
from thoth.train.benchmark.result_table import ResultTable
from thoth.train.win_record import WinRecord

A, B, C = (Contestant("player", name) for name in ("a", "b", "c"))


def table(*matches: tuple[Contestant, Contestant, float, int]) -> ResultTable:
    played = {(player, opponent): WinRecord(wins, games) for player, opponent, wins, games in matches}
    return ResultTable(played)


def test_the_pinned_agent_is_at_zero_and_one_that_beats_it_three_to_one_is_near_elos_191():
    ratings = Ratings.fitted(table((B, A, 300, 400)), A)
    pinned = present(ratings.rating(A))
    assert pinned.value == 0 and pinned.variance == 0
    # three to one is 400·log10(3) on Elo's scale; one prior game hardly moves it
    assert present(ratings.rating(B)).value == pytest.approx(400 * math.log10(3), abs=1)


def test_an_agent_that_never_lost_has_a_finite_rating():
    rating = present(Ratings.fitted(table((B, A, 10, 10)), A).rating(B))
    assert 0 < rating.value < math.inf and rating.margin < math.inf


def test_ratings_follow_who_beats_whom_without_playing_every_pair():
    ratings = Ratings.fitted(table((B, A, 30, 40), (C, B, 30, 40)), A)  # c never played a
    assert [agent for agent, _ in ratings.best()] == [C, B, A]


def test_more_games_make_a_rating_less_noisy():
    few = present(Ratings.fitted(table((B, A, 6, 10)), A).rating(B))
    many = present(Ratings.fitted(table((B, A, 600, 1000)), A).rating(B))
    assert many.margin < few.margin


def test_an_empty_table_rates_the_pinned_agent_alone():
    ratings = Ratings.fitted(table(), A)
    assert ratings.best() == [(A, ratings.rating(A))] and ratings.rating(B) is None
