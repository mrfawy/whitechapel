"""The jobs a config names: a path under one of a study's job folders
(runs/<label>/..., leagues/<label>/...), anywhere in its table (a run's
start, a league side's base, an opponent), names the job of that label, and
the job waits until that one is done."""

from collections.abc import Iterator, Sequence
from pathlib import Path, PurePath
from typing import Any

from thoth.agents.paths import portable


def namedLabels(table: dict[str, Any], folders: Sequence[Path]) -> list[str]:
    """The labels of the jobs the table names, each once, in the order it names them."""
    prefixes = [PurePath(portable(folder)) for folder in folders]
    labels = (_label(PurePath(portable(text)), prefixes) for text in _strings(table))
    return list(dict.fromkeys(label for label in labels if label is not None))


def _label(path: PurePath, prefixes: Sequence[PurePath]) -> str | None:
    """The label of the job folder `path` is in, if it is in one."""
    for prefix in prefixes:
        if path.is_relative_to(prefix) and path != prefix:
            return path.relative_to(prefix).parts[0]
    return None


def _strings(value: Any) -> Iterator[str]:
    """Every string in a table, at any depth."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
