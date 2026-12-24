"""A probe's result on disk: JSON beside the trace it measured,
<trace's folder>/probes/<probe>/<trace>.json (a run's:
training/checkpoints/<run>/traces/probes/moved/eval-2048.json), read back
through `PROBES` by the probe's name the result carries."""

import json
from pathlib import Path

from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_registry import PROBES, ProbeRegistry
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.probe_settings import plainSettings

PROBES_FOLDER = "probes"  # in a trace's folder, the results of the probes run on its traces


def resultPath(base: Path, probe: str) -> Path:
    """Where the probe's result on the trace at `base` (its base path) goes."""
    return base.parent / PROBES_FOLDER / probe / f"{base.name}.json"


def writeResult(result: ProbeResult, base: Path) -> Path:
    """The result saved beside the trace at `base` (its folder made if need be); its path."""
    path = resultPath(base, result.probe)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.toJson() + "\n")
    return path


def readResult(path: Path, *, probes: ProbeRegistry = PROBES) -> ProbeResult:
    """The result saved at `path`, as its probe's result class (the probe's in
    `probes`, by the name the result carries); ValueError for a file that isn't
    a probe's result."""
    try:
        values = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not a probe's result: {e}") from e
    if not isinstance(values, dict) or "probe" not in values:
        raise ValueError(f"{path} is not a probe's result: it names no probe")
    return probes.probe(values["probe"]).result.fromPlain(values)


def keptResult(probe: Probe, base: Path) -> ProbeResult | None:
    """The probe's result kept beside the trace at `base`, if one is and was
    measured with the probe's settings (a probe run again with others answers
    another question); None otherwise, or when the file is not one this code reads."""
    path = resultPath(base, probe.name)
    if not path.is_file():
        return None
    try:
        result = readResult(path)
    except ValueError:  # another form of the probe's result: measured again
        return None
    return result if result.settings == plainSettings(probe.settings) else None
