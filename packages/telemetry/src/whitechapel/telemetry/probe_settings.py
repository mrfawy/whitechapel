"""A probe's settings, from options as a command line gives them
(`--players heuristic cheater`) or as a config's table stands for them
(core/config_arguments.py `configArguments`): its options class's fields,
declared with `option` (core/option.py), read the way every command reads
them, so a setting has one name, default and help."""

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from whitechapel.core.config_options import addOptions, kebab, optionFields, optionsOf
from whitechapel.telemetry.settings_parser import SettingsParser


def settingsOf(options: type, arguments: Sequence[str], *, owner: str) -> Any:
    """An `options` made from `arguments`, every setting not given at its
    default; ValueError naming `owner` (the probe) for a setting it doesn't
    have or a value it refuses."""
    parser = SettingsParser(prog=owner, add_help=False, allow_abbrev=False)
    addOptions(parser, options)
    values, unknown = parser.parse_known_args(list(arguments))
    if unknown:
        given = unknown[0].removeprefix("--").split("=")[0]
        raise ValueError(f"{owner} has no setting {given} ({_known(options)})")
    return options(**optionsOf(options, values))


def settingNames(options: type) -> list[str]:
    """The settings' names, as a command line and a config's table give them."""
    return [kebab(f.name) for f in optionFields(options)]


def plainSettings(settings: Any) -> dict[str, Any]:
    """The settings as plain values, by field name, for a result."""
    return asdict(settings)


def _known(options: type) -> str:
    names = settingNames(options)
    return "its settings: " + ", ".join(names) if names else "it has no settings"
