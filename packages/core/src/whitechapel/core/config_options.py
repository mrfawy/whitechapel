"""A config dataclass's options (its fields made with `option`, core/option.py)
added to a command's parser, and read back as the config's values.

    addOptions(parser, TrainConfig)                      # --decisions, --eval-episodes, ...
    addOptions(parser, LeagueSide, prefix="police", side="police", opponent="jack")   # --police-main-budget
    config = TrainConfig(side=..., **optionsOf(TrainConfig, args))

A field's flag is its name in kebab case (evalEpisodes: --eval-episodes), after
the prefix; config files name it the same way (config_arguments.py: `[police]
main-budget`). Its type comes from its annotation: a bool is --flag/--no-flag, a
tuple or list takes any number of values, `X | None` takes an X; argparse checks
every value."""

import argparse
import re
import types
from dataclasses import MISSING, Field, fields
from typing import Any, Union, get_args, get_origin, get_type_hints

from whitechapel.core.option import HELP


def optionFields(config: type) -> list[Field]:
    """The config's fields that are options, in their order."""
    return [f for f in fields(config) if HELP in f.metadata]


def addOptions(parser: argparse.ArgumentParser, config: type, *, prefix: str = "", **names: str) -> None:
    """One option per option field of `config`, named after the field (with
    `prefix-` before it); `names` fill the help's `{side}`, `{opponent}`."""
    hints = get_type_hints(config)
    for f in optionFields(config):
        valueType, many = _valueType(hints[f.name])
        default = _default(f)
        flag = "--" + "-".join(part for part in (prefix, _kebab(f.name)) if part)
        text = f.metadata[HELP].format(**names) if names else f.metadata[HELP]
        if valueType is bool:
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=default, dest=_dest(prefix, f.name), help=text
            )
        elif many:
            parser.add_argument(
                flag, nargs="*", type=valueType, default=list(default), dest=_dest(prefix, f.name), help=text
            )
        else:
            parser.add_argument(flag, type=valueType, default=default, dest=_dest(prefix, f.name), help=text)


def optionsOf(config: type, args: argparse.Namespace, *, prefix: str = "") -> dict[str, Any]:
    """The values the options of `config` were given, by field name (a tuple
    field as a tuple), ready for `config(**...)` or `dataclasses.replace`."""
    hints = get_type_hints(config)
    values = {}
    for f in optionFields(config):
        value = getattr(args, _dest(prefix, f.name))
        values[f.name] = tuple(value) if value is not None and _container(hints[f.name]) is tuple else value
    return values


def _default(f: Field) -> Any:
    """The option's default: its field's (or its factory's); an option always has one."""
    if f.default_factory is not MISSING:
        return f.default_factory()
    if f.default is MISSING:
        raise ValueError(f"option {f.name} has no default")
    return f.default


def _valueType(annotation: Any) -> tuple[type, bool]:
    """A field's value type for argparse, and whether it holds many values:
    `int | None` is int; `tuple[str, ...]` and `list[str]` are str, many."""
    annotation = _withoutNone(annotation)
    if _container(annotation) is not None:
        return get_args(annotation)[0], True
    return annotation, False


def _container(annotation: Any) -> type | None:
    """tuple or list for a field of many values (None allowed or not), else None."""
    origin = get_origin(_withoutNone(annotation))
    return origin if origin in (tuple, list) else None


def _withoutNone(annotation: Any) -> Any:
    """`X | None` is X: a None default is the option's absence."""
    if get_origin(annotation) in (Union, types.UnionType):
        (annotation,) = [a for a in get_args(annotation) if a is not type(None)]
    return annotation


def _kebab(name: str) -> str:
    """evalGames -> eval-games."""
    return re.sub(r"([A-Z])", r"-\1", name).lower()


def _dest(prefix: str, name: str) -> str:
    """Where argparse keeps the option: the field's name, after its prefix."""
    return f"{prefix}_{name}" if prefix else name
