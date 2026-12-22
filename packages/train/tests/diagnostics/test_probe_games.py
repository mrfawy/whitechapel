"""The games a probe plays (train/diagnostics/probe_games.py)."""

import pytest

from whitechapel.toy.toy import CONNECT_FOUR, GAME, PLAYERS, RUNNERS
from whitechapel.train.diagnostics.probe_games import ProbeGames


def test_a_probes_games_are_the_same_for_the_same_seed():
    games = ProbeGames(RUNNERS, "greedy", ("greedy", "random"), (0.5, 0.5), 12, 3)
    assert games.seatings() == games.seatings()
    assert [s.seed for s in games.seatings()] == list(range(3, 15))
    assert {s.opponent for s in games.seatings()} == {"greedy", "random"}


def test_a_symmetric_populations_player_takes_both_seats_in_turn():
    seats = [s.seat for s in ProbeGames(PLAYERS, "greedy", ("random",), (1.0,), 4, 0).seatings()]
    assert seats == [*CONNECT_FOUR.sides, *CONNECT_FOUR.sides]
    assert {s.seat for s in ProbeGames(RUNNERS, "greedy", ("random",), (1.0,), 4, 0).seatings()} == {GAME.sides[0]}


def test_weights_that_dont_match_the_opponents_are_refused():
    with pytest.raises(ValueError, match="one weight each"):
        ProbeGames(RUNNERS, "greedy", ("greedy", "random"), (1.0,), 4, 0)
