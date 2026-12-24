from collections.abc import Sequence
from pathlib import Path

from whitechapel.probes.probe_listing import folderLines
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.result_files import writeResult
from whitechapel.telemetry.trace_files import readTrace, traceBases


class FolderProbing:
    """Probes run on every trace below a folder (the `probe` command on a
    folder): each result saved beside its trace and kept, by probe; a trace a
    probe can't answer (another game's version, no learner, no start network)
    is kept as refused, with why, and the other traces still run."""

    def __init__(self, probes: Sequence[Probe], folder: Path):
        self.probes, self.folder = list(probes), folder
        self.results: dict[str, list[tuple[Path, ProbeResult]]] = {probe.name: [] for probe in probes}
        self.refusals: dict[str, list[str]] = {probe.name: [] for probe in probes}

    def run(self) -> list[str]:
        """Every probe on every trace below the folder; a table per probe, a blank line between two."""
        bases = traceBases(self.folder)
        if not bases:
            return [f"no traces below {self.folder}"]
        for base in bases:
            self._onTrace(base)
        tables = [folderLines(p.name, self.folder, self.results[p.name], self.refusals[p.name]) for p in self.probes]
        return apart(tables)

    def _onTrace(self, base: Path) -> None:
        """Every probe on one trace, with one context: its players made once."""
        try:
            context = TraceContext.of(readTrace(base))
        except ValueError as e:  # not a trace of a game at its version
            for probe in self.probes:
                self.refusals[probe.name].append(f"{base.relative_to(self.folder)}: {e}")
            return
        for probe in self.probes:
            self._measure(probe, context, base)

    def _measure(self, probe: Probe, context: TraceContext, base: Path) -> None:
        try:
            result = probe.measure(context)
        except ValueError as e:  # a trace this probe can't answer: the others still run
            self.refusals[probe.name].append(f"{base.relative_to(self.folder)}: {e}")
            return
        writeResult(result, base)
        self.results[probe.name].append((base, result))


def apart(blocks: Sequence[list[str]]) -> list[str]:
    """Blocks of lines, a blank line between two."""
    lines: list[str] = []
    for block in blocks:
        if lines:
            lines.append("")
        lines += block
    return lines
