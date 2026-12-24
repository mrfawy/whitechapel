"""The shaper-moves probe (env/rl/probes/shaper_moves.py): how much each
registered shaper's potential moves a decision of its side."""

import pytest

from packages.env.tests.rl.probes.whitechapel_traces import context
from whitechapel.env.rl.probes.shaper_moves import ShaperMoves
from whitechapel.env.rl.shaping import SHAPERS
from whitechapel.env.rl.side import Side
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.probe_registry import PROBES


@pytest.fixture(scope="module")
def answer():
    traced = context()
    return traced, ShaperMoves(NoOptions()).measure(traced)


def test_every_registered_shaper_of_each_side_is_measured(answer):
    _, result = answer
    assert set(result.shapers) == {f"{side.value}:{name}" for side in Side for name in SHAPERS.names(side)}


def test_each_is_measured_at_its_sides_decisions_after_the_first(answer):
    traced, result = answer
    trace = traced.trace
    police = [sum(d.side == "police" for d in trace.decisionsOf(game)) for game in trace.games]
    assert result.shapers["police:pursuit"]["decisions"] == sum(max(decisions - 1, 0) for decisions in police)


def test_no_shaping_never_moves_and_pursuit_does(answer):
    _, result = answer
    assert result.shapers["police:none"] == {
        "decisions": result.shapers["police:pursuit"]["decisions"],
        "meanMove": 0.0,
        "movingShare": 0.0,
    }
    assert result.shapers["police:pursuit"]["meanMove"] > 0
    assert 0 < result.numbers()["police:pursuit:moving"] <= 1


def test_it_is_registered_by_the_env_package():
    assert PROBES.probe("shaper-moves") is ShaperMoves
