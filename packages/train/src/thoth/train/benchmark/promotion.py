from dataclasses import dataclass
from datetime import datetime
from typing import Any

from thoth.train.benchmark.challenger import Challenger


@dataclass(frozen=True)
class Promotion:
    """One record of a benchmark's log, a showdown that changed the slots:
    when, what its candidates came from (a league's name, when given), each
    pool's challengers it chose (by the pool's population's side value, best
    first, each with its showdown score), and the challengers they replaced.
    The latest record's challengers are every pool's, so it alone says the
    active pool."""

    when: datetime
    source: str | None
    challengers: dict[str, tuple[Challenger, ...]]
    replaced: dict[str, tuple[str, ...]]

    def record(self) -> dict[str, Any]:
        return {
            "when": self.when.isoformat(timespec="seconds"),
            "source": self.source,
            "challengers": {side: [c.record() for c in chosen] for side, chosen in self.challengers.items()},
            "replaced": {side: list(agents) for side, agents in self.replaced.items()},
        }

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "Promotion":
        return cls(
            datetime.fromisoformat(record["when"]),
            record["source"],
            {side: tuple(Challenger.fromRecord(c) for c in chosen) for side, chosen in record["challengers"].items()},
            {side: tuple(agents) for side, agents in record["replaced"].items()},
        )
