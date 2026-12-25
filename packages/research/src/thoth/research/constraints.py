import argparse
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from thoth.core.config_arguments import parsedTable
from thoth.core.config_options import addOptions, kebab, optionFields, optionsOf
from thoth.core.fingerprint import fingerprint
from thoth.core.game import Game
from thoth.core.option import option
from thoth.research import paths
from thoth.research.run_config import runConfig


@dataclass(frozen=True)
class Constraints:
    """What is fixed in a game's study, written by a person and never by the
    crew (packages/train/config/research/<game>.toml): the game, the
    decisions the study may spend, and a partial run config that always wins
    (`run`: any of a run config's keys and tables, none by default). The
    runner lays it over every run job's config as the job starts, whatever
    the job's config says, so a mistake or an ignored instruction can't change
    what it fixes. Its fingerprint, of the file's text, is recorded by every
    job that starts under it."""

    game: str = option(default="", helpText="the game the study trains, by the name it registers")
    totalBudget: int = option(default=0, helpText="the decisions the study may spend in all (0: none set)")
    run: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""

    @classmethod
    def load(cls, path: Path, game: Game) -> "Constraints":
        """The constraints `path` holds, for `game`'s study, checked: its keys
        are its own or a run config's (a key of neither, a bad value: ValueError)."""
        try:
            text = path.read_text()
            table = tomllib.loads(text)
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{path}: {e}") from e
        own = {key: table.pop(key) for key in [kebab(f.name) for f in optionFields(cls)] if key in table}
        parser = argparse.ArgumentParser(prog=str(path))
        addOptions(parser, cls)
        constraints = cls(run=table, fingerprint=fingerprint(text), **optionsOf(cls, parsedTable(parser, own)))
        if constraints.game != game.name:
            raise ValueError(f"{path} is the study of {constraints.game or 'no game'}, not of {game.name}")
        try:
            runConfig(game, constraints.overlaid({"game": game.name}))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
        return constraints

    @classmethod
    def forGame(cls, game: Game) -> "Constraints":
        """The constraints of the game's study, packages/train/config/research/<game>.toml."""
        return cls.load(paths.CONSTRAINTS / f"{game.name}.toml", game)

    def overlaid(self, table: dict[str, Any]) -> dict[str, Any]:
        """A run config's table with every key the constraints set at their value."""
        return overlaid(table, self.run)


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
