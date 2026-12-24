"""What the `probe` command prints (probes/probe_command.py): the registered
probes with their questions and settings, a probe's answer on one trace, and
a line of numbers per trace of a folder. Plain text in aligned columns, as
the `traces` command's (telemetry/text_table.py)."""

from collections.abc import Sequence
from itertools import chain
from pathlib import Path

from whitechapel.core.config_options import kebab, optionFields
from whitechapel.core.option import HELP
from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import aligned, count

DECIMALS = 4  # a number that isn't a count: a share, a divergence, an entropy
NO_NUMBER = "-"  # a trace whose result hasn't the folder's other traces' number
INDENT = "  "


def probeList() -> list[str]:
    """Every registered probe: its name and question, then each setting with its default."""
    lines = ["probes:"]
    for name in PROBES.names():
        probe = PROBES.probe(name)
        lines += [f"{INDENT}{name}", f"{INDENT * 3}{probe.question()}", *_settings(probe)]
    return lines


def traceLines(result: ProbeResult, base: Path, saved: Path) -> list[str]:
    """A probe's answer on the trace at `base`: what was asked of which trace,
    its text, its numbers, and where it was saved."""
    settings = ", ".join(f"{name} {_value(value)}" for name, value in result.settings.items())
    facts = [
        ["probe", result.probe],
        ["trace", str(base)],
        ["game", f"{result.game}, version {result.gameVersion}"],
        *([["settings", settings]] if settings else []),
        ["saved", str(saved)],
    ]
    numbers = aligned([[shortSpec(name), number(value)] for name, value in result.numbers().items()])
    return [*aligned(facts), "", result.text(), "", *numbers]


def folderLines(
    probe: str, folder: Path, results: Sequence[tuple[Path, ProbeResult]], refusals: Sequence[str]
) -> list[str]:
    """A probe over a folder's traces: a line of numbers per trace it answered
    (by its path from the folder), then the traces it refused, a line each."""
    names = list(dict.fromkeys(chain.from_iterable(result.numbers() for _, result in results)))
    rows = [[str(base.relative_to(folder)), *_numbers(result, names)] for base, result in results]
    table = aligned([["trace", *map(shortSpec, names)], *rows]) if rows else []
    answered = f"{probe}: {count(len(results))} {_traces(len(results))}, each result in its folder's probes/{probe}/"
    return [*table, "", answered, *(f"refused: {refusal}" for refusal in refusals)]


def number(value: float) -> str:
    """A count as a whole number with thousands separators, any other with DECIMALS decimals."""
    return count(int(value)) if float(value).is_integer() else f"{value:.{DECIMALS}f}"


def _numbers(result: ProbeResult, names: Sequence[str]) -> list[str]:
    numbers = result.numbers()
    return [number(numbers[name]) if name in numbers else NO_NUMBER for name in names]


def _settings(probe: type[Probe]) -> list[str]:
    """The probe's settings, a line each: its flag, its default and its help."""
    defaults = probe.options()
    rows = [_setting(f.name, getattr(defaults, f.name), f.metadata[HELP]) for f in optionFields(probe.options)]
    return [f"{INDENT * 3}{line}" for line in aligned(rows)]


def _setting(name: str, default: object, helpText: str) -> list[str]:
    return [f"--{kebab(name)}", f"default {_value(default)}", helpText]


def _value(value: object) -> str:
    """A setting's value as it is typed: a list's items after one another."""
    return " ".join(map(str, value)) if isinstance(value, list | tuple) else str(value)


def _traces(number: int) -> str:
    return "trace" if number == 1 else "traces"
