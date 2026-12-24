from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.result_files import keptResult, writeResult
from whitechapel.telemetry.trace_files import readTrace


@dataclass
class TraceAnswers:
    """What probes answered on one trace: each probe's result, by its name, and
    why each probe that couldn't answer refused (another game's version, no
    learner, a bot where a network is asked, no trace at all)."""

    results: dict[str, ProbeResult] = field(default_factory=dict)
    refusals: dict[str, str] = field(default_factory=dict)

    @classmethod
    def measured(cls, probes: Sequence[Probe], base: Path) -> "TraceAnswers":
        """Every probe on the trace at `base`, with one context (its players
        made once), each result saved beside the trace (telemetry/result_files.py);
        a trace that can't be read, or isn't of a game at its version, refused by every probe."""
        if not probes:
            return cls()
        try:
            context = TraceContext.of(readTrace(base))
        except ValueError as e:  # no trace there, or not one of a game at its version
            return cls({}, {probe.name: str(e) for probe in probes})
        answers = cls()
        for probe in probes:
            answers.measure(probe, context, base)
        return answers

    @classmethod
    def kept(cls, probes: Sequence[Probe], base: Path) -> "TraceAnswers":
        """Every probe's result on the trace at `base`: the one kept beside it when
        there is one with the probe's settings, else measured now (and kept), so a
        trace is probed once."""
        kept = {probe.name: keptResult(probe, base) for probe in probes}
        found = {name: result for name, result in kept.items() if result is not None}
        fresh = cls.measured([probe for probe in probes if probe.name not in found], base)
        return cls(found | fresh.results, fresh.refusals)

    def measure(self, probe: Probe, context: TraceContext, base: Path) -> None:
        """The probe's answer on the context's trace (at `base`), saved beside it, or why it refused."""
        try:
            result = probe.measure(context)
        except ValueError as e:  # a trace this probe can't answer: the others still run
            self.refusals[probe.name] = str(e)
            return
        writeResult(result, base)
        self.results[probe.name] = result
