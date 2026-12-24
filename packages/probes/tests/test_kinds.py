"""The kinds probe (probes/kinds.py): each side's decisions of each kind per
game, as the game names them (`Game.actionKind`: every toy move is a "move")."""

from collections import Counter

from packages.probes.tests.toy_traces import BOTS, recorded
from whitechapel.probes.kinds import Kinds
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions


def test_each_sides_decisions_are_counted_by_kind_per_game(tmp_path):
    trace = recorded(tmp_path / "eval-0", [BOTS])
    result = Kinds(NoOptions()).measure(TraceContext.of(trace))
    decisions = Counter(decision.side for decision in trace.decisions)
    games = len(trace.games)
    assert result.games == games
    assert result.kinds == {
        "runner": {"move": decisions["runner"] / games},
        "chaser": {"move": decisions["chaser"] / games},
    }
    assert result.numbers() == {"runner:move": decisions["runner"] / games, "chaser:move": decisions["chaser"] / games}


def test_its_result_names_the_probe_and_the_trace(tmp_path):
    trace = recorded(tmp_path / "eval-0", [BOTS])
    result = Kinds(NoOptions()).measure(TraceContext.of(trace))
    about = (result.probe, result.settings, result.trace, result.game, result.gameVersion)
    assert about == ("kinds", {}, "eval-0", "toy", 1)
    assert result.text().startswith("Decisions of each kind per game, over 4 games: runner: move ")
