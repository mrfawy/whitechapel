"""The moved probe (probes/moved.py): how far the learner's network has moved
from the start its checkpoint records, at the learner's positions."""

import pytest

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.probes.moved import Moved
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.toy.toy_side import ToySide

MOVED = Moved(NoOptions())


def evaluated(tmp_path, runner: str):
    """A trace of the runner's network against the chaser's bots in turn."""
    return recorded(
        tmp_path / "traces" / "eval-2",
        [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}],
    )


def test_a_learner_that_is_its_own_start_hasnt_moved(tmp_path):
    path = tmp_path / "evaluations" / "2.pt"
    runner = network(path, ToySide.runner, start=str(path))
    trace = evaluated(tmp_path, runner)
    result = MOVED.measure(TraceContext.of(trace))
    assert result.positions == sum(decision.side == "runner" for decision in trace.decisions)
    assert (result.changed, result.klFromStart) == (0.0, pytest.approx(0.0, abs=1e-12))
    assert result.entropy > 0
    assert (result.side, result.learner, result.start) == ("runner", runner, runner)


def test_a_learner_away_from_its_start_has_moved(tmp_path):
    start = network(tmp_path / "start.pt", ToySide.runner, seed=1)
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner, start=start, seed=2)
    result = MOVED.measure(TraceContext.of(evaluated(tmp_path, runner)))
    assert result.klFromStart > 0
    assert 0 <= result.changed <= 1


def test_a_learner_that_records_no_start_is_refused(tmp_path):
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner)
    with pytest.raises(ValueError, match="records no start network: its run began from a new one"):
        MOVED.measure(TraceContext.of(evaluated(tmp_path, runner)))


def test_a_learner_that_is_a_bot_is_refused(tmp_path):
    trace = evaluated(tmp_path, "greedy")
    with pytest.raises(ValueError, match="the moved probe asks a network: greedy is a bot, not a checkpoint"):
        MOVED.measure(TraceContext.of(trace))
