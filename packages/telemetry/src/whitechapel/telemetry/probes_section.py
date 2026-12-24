"""The [probes] section of a config, wherever probes are named
(doc/telemetry.md, "Probes"):

    [probes]
    active = ["moved", "agreement"]  # the probes to run, by name

    [probes.agreement]               # a probe's own settings, under its name
    players = ["heuristic", "cheater"]

A probe without settings needs no table. Every table is checked when the file
loads (a probe's name, its settings' names and values), and only the active
probes run: a table of a probe not in `active` is kept for later."""

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from whitechapel.core.config_arguments import configArguments
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_registry import PROBES, ProbeRegistry

SECTION, ACTIVE = "probes", "active"


def probesFrom(file: Path, *, probes: ProbeRegistry = PROBES) -> list[Probe]:
    """The active probes of a TOML file's [probes] section, with their settings;
    ValueError for a file without the section, or one `probesOf` refuses."""
    try:
        table = tomllib.loads(file.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{file}: {e}") from e
    if not isinstance(table.get(SECTION), dict):
        raise ValueError(f"{file} has no [{SECTION}] section")
    try:
        return probesOf(table[SECTION], probes=probes)
    except ValueError as e:
        raise ValueError(f"{file}: {e}") from e


def probesOf(section: Mapping[str, Any], *, probes: ProbeRegistry = PROBES) -> list[Probe]:
    """The section's active probes, in its order, each with its table's settings
    (none: the defaults), found in `probes`; ValueError for an unknown probe or
    setting, anywhere."""
    active = _active(section)
    configured = {name: _configured(probes, name, table) for name, table in _tables(section).items()}  # all checked
    return [configured[name] if name in configured else _configured(probes, name, {}) for name in active]


def _active(section: Mapping[str, Any]) -> list[str]:
    """The names `active` lists."""
    active = section.get(ACTIVE)
    if not isinstance(active, list) or not all(isinstance(name, str) for name in active):
        raise ValueError(f"[{SECTION}] {ACTIVE} is a list of probe names")
    return active


def _tables(section: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The probes' tables, by the probe's name."""
    tables = {key: value for key, value in section.items() if key != ACTIVE}
    if any(not isinstance(table, dict) for table in tables.values()):
        raise ValueError(f"[{SECTION}] holds {ACTIVE} and a table per probe ([{SECTION}.<name>]), nothing else")
    return tables


def _configured(probes: ProbeRegistry, name: str, table: dict[str, Any]) -> Probe:
    """The probe `name` with its table's settings."""
    return probes.probe(name).withSettings(configArguments(table))
