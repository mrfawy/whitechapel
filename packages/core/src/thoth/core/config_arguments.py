"""A command's options read from a TOML file (its package's config/<command>.toml), so
that `make league` needs nothing typed: the file holds what differs from the
defaults, and the defaults stay in the code that owns them.

A key is a flag without its dashes (`eval-games = 40` is `--eval-games
40`; an underscore counts as a dash), and a [table] prefixes its keys (`net`
under [jack.actor] is `--jack-actor-net`). true and false are `--flag` and `--no-flag`, and a
list is the flag with every item; a table in a list is one item, its JSON text, which the
command reads back (`values = [{net = "gnn", layers = 2}]`).
The file becomes command-line arguments that come before the ones typed, so a flag typed
for one run wins over the file, and argparse checks the file's values as it checks typed
ones. A key is a whole option's name: argparse's abbreviations are off, so a key that is only the
start of one (`generation` for `generations`) is refused as no such key, not read as the option."""

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

CONFIG_HELP = (
    "a TOML file of these options: each key is a flag without its dashes, a [table] prefixes its keys "
    "(net under [jack.actor] is --jack-actor-net); a flag typed here wins over the file"
)


def parseWithConfig(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse `argv` with `parser`, after the options of the file named by --config."""
    parser.add_argument("--config", type=Path, default=None, help=CONFIG_HELP)
    _wholeNames(parser)
    typed = sys.argv[1:] if argv is None else list(argv)
    config, fromFile = _fromFile(parser, typed)
    # the file's options are checked with the typed ones: an option the command
    # requires may be typed instead of in the file
    _, unknown = parser.parse_known_args(fromFile + typed)
    unknown = [argument for argument in unknown if argument in fromFile]
    keys = [argument.removeprefix("--").split("=")[0] for argument in unknown if argument.startswith("--")]
    if unknown:
        parser.error(f"{config}: no such option: {', '.join(keys) or ' '.join(unknown)} (see --help)")
    return parser.parse_args(fromFile + typed)


def knownWithConfig(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """The options `parser` knows, from `argv` and the file named by --config;
    the others are left for the command's whole parser. A command reads what
    its other options depend on this way first (training: the game, whose
    sides and settings become options)."""
    typed = sys.argv[1:] if argv is None else list(argv)
    parser.add_argument("--config", type=Path, default=None)
    _wholeNames(parser)
    _, fromFile = _fromFile(parser, typed)
    known, _ = parser.parse_known_args(fromFile + typed)
    return known


def parsedTable(parser: argparse.ArgumentParser, table: dict[str, Any]) -> argparse.Namespace:
    """The options a TOML table stands for (`configArguments`), parsed by
    `parser`, for a file a library reads rather than a command (a benchmark, a
    study's constraints, a queued job's config): a key the parser hasn't got or a
    bad value is a ValueError, not the end of the program. `parser` is the
    caller's own, made for this table, and its options all have defaults or
    are in the table."""
    parser.exit_on_error = False
    _wholeNames(parser)
    try:
        known, unknown = parser.parse_known_args(configArguments(table))
    except argparse.ArgumentError as e:
        raise ValueError(str(e)) from e
    if unknown:
        keys = [argument.removeprefix("--").split("=")[0] for argument in unknown if argument.startswith("--")]
        raise ValueError(f"no such key: {', '.join(keys) or ' '.join(unknown)}")
    return known


def _fromFile(parser: argparse.ArgumentParser, typed: list[str]) -> tuple[Path | None, list[str]]:
    """The file --config names, and the arguments its options stand for. The
    file is found with a parser of its own: an option `parser` requires may be
    in the file."""
    finder = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    finder.add_argument("--config", type=Path, default=None)
    found, _ = finder.parse_known_args(typed)
    if found.config is None:
        return None, []
    try:
        return found.config, configArguments(tomllib.loads(found.config.read_text()))
    except (OSError, tomllib.TOMLDecodeError, ValueError) as e:
        parser.error(f"{found.config}: {e}")


def _wholeNames(parser: argparse.ArgumentParser) -> None:
    """Options by their whole names only: argparse's default reads the start
    of one as the option, so a mistyped key that is a prefix would pass."""
    parser.allow_abbrev = False


def configArguments(table: dict[str, Any], prefix: str = "") -> list[str]:
    """The command-line arguments that a TOML table stands for."""
    arguments: list[str] = []
    for key, value in table.items():
        name = prefix + key.replace("_", "-")
        if isinstance(value, dict):
            arguments += configArguments(value, name + "-")
        elif isinstance(value, bool):  # before the numbers: a bool is an int
            arguments.append(f"--{name}" if value else f"--no-{name}")
        elif isinstance(value, list):
            arguments += [f"--{name}", *(listItem(name, item) for item in value)]
        else:
            arguments.append(f"--{name}={scalar(name, value)}")  # with "=", a value may start with a dash
    return arguments


def listItem(name: str, item: Any) -> str:
    """One item of a list: a table as its JSON text, else a scalar."""
    if isinstance(item, dict):
        return json.dumps(item)
    return scalar(name, item)


def scalar(name: str, value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise ValueError(f"{name}: {value!r} is not a string or a number")
    return str(value)
