import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thoth.core.game import Game


@dataclass(frozen=True)
class Constraints:
    """A partial config of one kind of a study's jobs, written by a person and
    never by the research agent (packages/research/config/<game>/: train_constraints.toml
    over its run jobs, league_constraints.toml over its league jobs; empty:
    nothing fixed). It is laid over every job of its kind as the job starts,
    whatever the job's config says, so a mistake or an ignored instruction
    can't change what it fixes."""

    path: Path
    table: dict[str, Any]

    @classmethod
    def load(cls, path: Path, game: Game, parse: Callable[[Game, dict[str, Any]], object]) -> "Constraints":
        """The constraints `path` holds for `game`, checked by `parse`, as a
        config of their kind of job is read (a key it hasn't got, a bad value:
        ValueError naming the file)."""
        try:
            constraints = cls(path, tomllib.loads(path.read_text()))
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{path}: {e}") from e
        try:
            parse(game, constraints.overlaid({"game": game.name}))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
        return constraints

    def overlaid(self, table: dict[str, Any]) -> dict[str, Any]:
        """A job's config with every key the constraints set at their value."""
        return overlaid(table, self.table)


def overlaid(table: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`table` with every key of `over` at its value, at any depth: a table in
    both is laid over, anything else replaced (a key's - and _ alike, as a
    config file reads them)."""
    merged = dict(table)
    for key, value in over.items():
        mine = _sameKey(merged, key)
        below = merged.pop(mine) if mine is not None else None
        merged[key] = overlaid(below, value) if isinstance(value, dict) and isinstance(below, dict) else value
    return merged


def _sameKey(table: dict[str, Any], key: str) -> str | None:
    """The key of `table` that names what `key` names, if it has one."""
    return next((mine for mine in table if mine.replace("_", "-") == key.replace("_", "-")), None)
