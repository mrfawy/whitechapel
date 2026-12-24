"""The `probe` command (doc/telemetry.md, "Probes"): a probe run by hand on a
trace, or on every trace below a folder, its results saved beside the traces
(or a config's active probes, with --config)."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from whitechapel.probes.folder_probing import FolderProbing, apart
from whitechapel.probes.probe_listing import probeList, traceLines
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.probes_section import probesFrom
from whitechapel.telemetry.result_files import writeResult
from whitechapel.telemetry.trace_files import readTrace, traceAt

DESCRIPTION = """\
Probes over traces. A probe answers one question about traced games
(doc/telemetry.md, "Probes"): it reads a trace (a run's evaluation games,
training/checkpoints/<run>/traces/eval-<decisions>; a league's matches; the
games played on the board) and replays the positions
it needs, asking the game or a player there; it never plays new games. Its
result is saved as JSON beside the trace, <trace's folder>/probes/<probe>/<trace>.json.
The learner of a trace is the side whose one player played all its games."""

EXAMPLES = """\
examples:
  uv run probe kinds <trace>                      its decisions of each kind per game
                                                  (<trace>: .../traces/eval-49152, or either of its files)
  uv run probe moved training/checkpoints/<run>   a line per trace below a folder: a run's evaluations
  uv run probe agreement <trace> --players heuristic cheater
                                                  a probe's settings, after the path
  uv run probe --config <file> <folder or trace>  the probes its [probes] section makes active
  make probe PROBE=<name> TRACE=<folder or trace> [ARGS="--players heuristic"]
  make probe CONFIG=<file> TRACE=<folder or trace>
                                                  the same, through make"""


def parser() -> argparse.ArgumentParser:
    epilog = "\n".join([EXAMPLES, "", *probeList()])
    p = argparse.ArgumentParser(
        prog="probe",
        description=DESCRIPTION,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,  # a probe's settings are its own options: none is taken for the command's
    )
    words = "a probe's name and a folder or trace; with --config, the path alone"
    p.add_argument("words", nargs="*", metavar="name path", help=words)
    p.add_argument(
        "--config", type=Path, default=None, help="a TOML file whose [probes] section names the probes to run"
    )
    return p


def output(words: Sequence[str], config: Path | None, settings: Sequence[str]) -> list[str]:
    """What the probes chosen say about the path: a trace's answers, or a line
    per trace below a folder; ValueError for a choice or a path it can't take."""
    probes, path = _chosen(words, config, settings)
    if path.is_dir():
        return FolderProbing(probes, path).run()
    base = traceAt(path)
    context = TraceContext.of(readTrace(base))
    results = [probe.measure(context) for probe in probes]
    return apart([traceLines(result, base, writeResult(result, base)) for result in results])


def main(argv: list[str] | None = None) -> None:
    command = parser()
    args, settings = command.parse_known_args(argv)
    if not args.words and args.config is None:
        command.print_help()
        return
    try:
        lines = output(args.words, args.config, settings)
    except (ValueError, OSError) as e:  # a probe or setting it doesn't know, a path it can't read, a trace refused
        raise SystemExit(str(e)) from e
    print("\n".join(lines))


def _chosen(words: Sequence[str], config: Path | None, settings: Sequence[str]) -> tuple[list[Probe], Path]:
    """The probes the arguments name, with their settings, and the path to run them on."""
    if config is not None:
        if len(words) != 1 or settings:
            raise ValueError("with --config, give one folder or trace, and the settings in the file's tables")
        return probesFrom(config), Path(words[0])
    if len(words) != 2:
        names = ", ".join(PROBES.names())
        raise ValueError(f"give a probe's name and a folder or trace (the registered probes: {names})")
    name, path = words
    return [PROBES.probe(name).withSettings(settings)], Path(path)
