"""The probe command's context (probes/trace_context.py): players made by
agents.makePolicy, once each, and a trace it can't replay refused when it is made."""

from dataclasses import replace

import pytest

from packages.probes.tests.toy_traces import BOTS, network, recorded
from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_positions import positions
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide


def test_a_player_is_a_bot_or_a_network_made_once_per_side_and_spec(tmp_path):
    context = TraceContext.of(recorded(tmp_path / "eval-0", [BOTS]))
    assert context.player(ToySide.runner, "greedy") is context.player(ToySide.runner, "greedy")
    assert context.player(ToySide.chaser, "greedy").side == ToySide.chaser
    runner = network(tmp_path / "runner.pt", ToySide.runner)
    assert isinstance(context.player(ToySide.runner, runner), TrainedPolicy)


def test_its_replay_gives_every_position_of_a_game(tmp_path):
    trace = recorded(tmp_path / "eval-0", [BOTS])
    row = trace.games[0]
    assert [p.decision for p in positions(TraceContext.of(trace), row)] == trace.decisionsOf(row)


def test_a_trace_of_another_version_or_without_games_is_refused(tmp_path):
    trace = recorded(tmp_path / "eval-0", [BOTS])
    with pytest.raises(ValueError, match="version"):
        TraceContext.of(replace(trace, gameVersion=GAME.version + 1))
    with pytest.raises(ValueError, match="trace empty has no games to probe"):
        TraceContext.of(Trace.of("empty", GAME))
