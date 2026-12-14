"""A config dataclass's options (its fields made with `option`, core/option.py)
added to a command's parser, and read back as the config's values.

    addOptions(parser, TrainConfig)                      # --decisions, --eval-episodes, ...
    addOptions(parser, LeagueSide, prefix="police", side="police", opponent="jack")   # --police-main-budget
    config = TrainConfig(side=..., **optionsOf(TrainConfig, args))

A field's flag is its name in kebab case (evalEpisodes: --eval-episodes), after
the prefix; config files name it the same way (config_arguments.py: `[police]
main-budget`). Its type comes from its annotation: a bool is --flag/--no-flag, a
tuple or list takes any number of values, `X | None` takes an X, an enum takes
one of its values; argparse checks every value. With `many`, each option takes
one or more values (a network selection's grid of shapes)."""

import argparse
import re
import types
from dataclasses import MISSING, Field, fields
from enum import Enum
from typing import Any, Union, get_args, get_origin, get_type_hints

from whitechapel.core.option import HELP


def optionFields(config: type) -> list[Field]:
    """The config's fields that are options, in their order."""
    return [f for f in fields(config) if HELP in f.metadata]


def addOptions(
    parser: argparse.ArgumentParser, config: type, *, prefix: str = "", many: bool = False, **names: str
) -> None:
    """One option per option field of `config`, named after the field (with
    `prefix-` before it); `names` fill the help's `{side}`, `{opponent}` and so
    on. With `many`, each takes one or more values, its default a list of one."""
    hints = get_type_hints(config)
    for f in optionFields(config):
        parser.add_argument(
            "--" + "-".join(part for part in (prefix, _kebab(f.name)) if part),
            dest=_dest(prefix, f.name),
            help=f.metadata[HELP].format(**names) if names else f.metadata[HELP],
            **_valueArguments(hints[f.name], _default(f), many=many),
        )


def optionsOf(config: type, args: argparse.Namespace, *, prefix: str = "", many: bool = False) -> dict[str, Any]:
    """The values the options of `config` were given, by field name (a tuple
    field as a tuple), ready for `config(**...)` or `dataclasses.replace`; with
    `many`, each field's list of values."""
    hints = get_type_hints(config)
    values = {}
    for f in optionFields(config):
        value = getattr(args, _dest(prefix, f.name))
        if not many and value is not None and _container(hints[f.name]) is tuple:
            value = tuple(value)
        values[f.name] = value
    return values


def _valueArguments(annotation: Any, default: Any, *, many: bool) -> dict[str, Any]:
    """How argparse reads an option's values, from its field's annotation and default."""
    valueType, isSequence = _valueType(annotation)
    if many:
        return _choices(valueType) | {"nargs": "+", "type": valueType, "default": [default]}
    if valueType is bool:
        return {"action": argparse.BooleanOptionalAction, "default": default}
    if isSequence:
        return _choices(valueType) | {"nargs": "*", "type": valueType, "default": list(default)}
    return _choices(valueType) | {"type": valueType, "default": default}


def _choices(valueType: type) -> dict[str, Any]:
    """An enum's values as the option's choices; nothing for other types."""
    if isinstance(valueType, type) and issubclass(valueType, Enum):
        return {"choices": list(valueType), "metavar": "{" + ",".join(e.value for e in valueType) + "}"}
    return {}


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
