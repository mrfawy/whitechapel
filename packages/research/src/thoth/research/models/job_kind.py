from enum import Enum
from typing import Any

LEAGUE_KEY = "name"  # a league config's identity; a run config has none: its run-label is its


class JobKind(str, Enum):
    """What a job runs: a run config (`make train`'s) or a league config
    (`make league`'s), told apart by the league's `name`. Saved by name: the
    names stay."""

    run = "run"
    league = "league"

    @classmethod
    def of(cls, table: dict[str, Any]) -> "JobKind":
        """The kind of job a config's table is."""
        return cls.league if LEAGUE_KEY in table else cls.run
