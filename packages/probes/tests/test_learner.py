"""The side a trace's probes measure (probes/learner.py): the side whose one
player played every game, or the checkpoint's when both sides kept one."""

from dataclasses import replace

import pytest

from packages.probes.tests.seated_traces import seatedNetwork, seatedTrace
from packages.probes.tests.toy_traces import network, recorded
from thoth.probes.learner import Learner
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_side import ToySide

RANDOM_RUNNER = {ToySide.runner: "random", ToySide.chaser: "greedy"}
GREEDY_RUNNER = {ToySide.runner: "greedy", ToySide.chaser: "greedy"}


def test_the_learner_is_the_side_whose_one_player_played_every_game(tmp_path):
    trace = recorded(tmp_path / "eval-0", [RANDOM_RUNNER, GREEDY_RUNNER])
    assert Learner.of(trace, GAME) == Learner(ToySide.chaser, "greedy")


def test_when_both_sides_kept_one_player_the_learner_is_the_checkpoint(tmp_path):
    runner = network(tmp_path / "run" / "evaluations" / "0.pt", ToySide.runner)
    trace = recorded(tmp_path / "eval-0", [{ToySide.runner: runner, ToySide.chaser: "greedy"}])
    assert Learner.of(trace, GAME) == Learner(ToySide.runner, runner)


def test_a_trace_where_both_sides_kept_one_bot_has_no_learner(tmp_path):
    trace = recorded(tmp_path / "eval-0", [RANDOM_RUNNER])
    with pytest.raises(ValueError, match="trace eval-0 has no learner: both sides have one player in every game"):
        Learner.of(trace, GAME)


def test_a_trace_where_both_sides_changed_players_has_no_learner(tmp_path):
    swapped = {ToySide.runner: "random", ToySide.chaser: "random"}
    trace = recorded(tmp_path / "eval-0", [RANDOM_RUNNER, GREEDY_RUNNER, swapped])
    with pytest.raises(ValueError, match="trace eval-0 has no learner: no side has one player in every game"):
        Learner.of(trace, GAME)


def test_when_both_sides_kept_one_network_the_learner_is_the_evaluations_own(tmp_path):
    # a main exploiter's evaluation against the other side's main: the exploiter's network is the evaluation's
    runner = network(tmp_path / "run" / "evaluations" / "512.pt", ToySide.runner)
    chaser = network(tmp_path / "main" / "last.pt", ToySide.chaser)
    trace = recorded(tmp_path / "eval-512", [{ToySide.runner: runner, ToySide.chaser: chaser}])
    assert Learner.of(trace, GAME) == Learner(ToySide.runner, runner)
    other = recorded(tmp_path / "eval-1024", [{ToySide.runner: runner, ToySide.chaser: chaser}])
    with pytest.raises(ValueError, match="neither is the trace's evaluation's network"):
        Learner.of(other, GAME)


def test_a_symmetric_games_learner_is_the_player_of_every_game_in_whichever_seat(tmp_path):
    learner = seatedNetwork(tmp_path / "run" / "evaluations" / "0.pt")
    trace = seatedTrace(tmp_path / "eval-0", learner)
    found = Learner.of(trace, TICTACTOE)
    assert (found.side, found.spec) == (TicTacToeSide.cross, learner)
    assert [found.seatIn(row) for row in trace.games] == [TicTacToeSide.cross, TicTacToeSide.nought] * 3


def test_a_symmetric_trace_whose_one_player_played_both_seats_of_a_game_has_no_learner(tmp_path):
    learner = seatedNetwork(tmp_path / "run" / "evaluations" / "0.pt")
    trace = seatedTrace(tmp_path / "eval-0", learner)
    selfPlay = replace(trace.games[0], players={"cross": learner, "nought": learner})
    with pytest.raises(ValueError, match="played both seats of game 0"):
        Learner.of(replace(trace, games=[selfPlay, *trace.games[1:]]), TICTACTOE)
