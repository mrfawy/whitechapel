"""Probes on one trace (probes/trace_answers.py): each result kept beside the
trace, a probe that can't answer refused with why, and kept results read back
instead of measured again."""

from packages.probes.tests.toy_traces import BOTS, network, recorded
from whitechapel.probes.kinds import Kinds
from whitechapel.probes.moved import Moved
from whitechapel.probes.trace_answers import TraceAnswers
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.result_files import resultPath
from whitechapel.toy.toy_side import ToySide

PROBES = [Kinds(NoOptions()), Moved(NoOptions())]


def test_every_probe_answers_or_says_why_not_and_its_result_is_kept(tmp_path):
    base = tmp_path / "traces" / "eval-0"
    recorded(base, [BOTS, {ToySide.runner: "random", ToySide.chaser: "random"}])  # a bot learner: no network to ask
    answers = TraceAnswers.measured(PROBES, base)
    assert set(answers.results) == {"kinds"} and resultPath(base, "kinds").is_file()
    assert "moved" in answers.refusals and "asks a network" in answers.refusals["moved"]


def test_a_missing_trace_is_refused_by_every_probe(tmp_path):
    answers = TraceAnswers.measured(PROBES, tmp_path / "traces" / "eval-0")
    assert answers.results == {} and set(answers.refusals) == {"kinds", "moved"}
    assert all("is not a trace" in why for why in answers.refusals.values())


def test_kept_results_are_read_back_and_only_the_missing_ones_measured(tmp_path):
    path = tmp_path / "evaluations" / "0.pt"
    runner = network(path, ToySide.runner, start=str(path))
    base = tmp_path / "traces" / "eval-0"
    recorded(base, [{ToySide.runner: runner, ToySide.chaser: "greedy"}])
    first = TraceAnswers.kept(PROBES[:1], base)
    written = resultPath(base, "kinds").stat().st_mtime_ns
    both = TraceAnswers.kept(PROBES, base)
    assert both.results["kinds"] == first.results["kinds"] and set(both.results) == {"kinds", "moved"}
    assert resultPath(base, "kinds").stat().st_mtime_ns == written  # read back, not measured again
    assert resultPath(base, "moved").is_file()
