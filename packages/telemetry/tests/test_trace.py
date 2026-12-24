"""A trace's rows (telemetry/trace.py): numbered in the order games finish, and joined into one."""

import pytest

from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace
from whitechapel.toy.toy import GAME


def oneGame(name: str, seeds: list[int]) -> Trace:
    """A toy trace of games of the given seeds, one move each."""
    trace = Trace.of(name, GAME)
    for seed in seeds:
        number = trace.nextGame
        trace.add(GameRow(name, number, seed, "short", {}, "runner"), [DecisionRow(number, 0, "runner", seed)])
    return trace


def test_a_trace_is_of_its_game_at_its_version():
    trace = Trace.of("eval-0", GAME)
    assert (trace.name, trace.game, trace.gameVersion) == ("eval-0", "toy", GAME.version)


def test_a_game_takes_the_next_number_or_is_refused():
    trace = oneGame("t", [5])
    with pytest.raises(ValueError, match="don't follow"):
        trace.add(GameRow("t", 0, 6, "short", {}, "runner"), [])


def test_joined_traces_number_their_games_again_in_their_order():
    whole = Trace.joined("eval-512", [oneGame("", [1, 2]), oneGame("", [3])])
    assert [(game.trace, game.game, game.seed) for game in whole.games] == [
        ("eval-512", 0, 1),
        ("eval-512", 1, 2),
        ("eval-512", 2, 3),
    ]
    assert whole.decisionsOf(whole.games[2]) == [DecisionRow(2, 0, "runner", 3)]


def test_traces_of_different_games_do_not_join():
    other = Trace("", "toy", GAME.version + 1)
    with pytest.raises(ValueError, match="one game"):
        Trace.joined("t", [oneGame("", [1]), other])


def test_a_game_is_found_by_its_number_or_its_absence_said():
    trace = oneGame("t", [5, 6])
    assert trace.gameNumbered(1).seed == 6
    with pytest.raises(ValueError, match="trace t has 2 games, numbered from 0: there is no game 2"):
        trace.gameNumbered(2)
