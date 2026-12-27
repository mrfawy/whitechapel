from dataclasses import dataclass
from typing import Any

from thoth.agents.paths import portable
from thoth.agents.spec import isCheckpoint


@dataclass(frozen=True, order=True)
class Contestant:
    """An agent in a benchmark's games: the population it plays for (its
    side's value) and its name (specName), all that tells two apart: a bot
    and a checkpoint never change under their name."""

    side: str
    agent: str

    def record(self) -> dict[str, Any]:
        return {"side": self.side, "agent": self.agent}

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "Contestant":
        return cls(record["side"], record["agent"])


def specName(spec: str) -> str:
    """A spec as two of them compare, and as the benchmark keeps it: a checkpoint by its path from the root."""
    return portable(spec) if isCheckpoint(spec) else spec
