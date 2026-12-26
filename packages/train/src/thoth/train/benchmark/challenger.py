from dataclasses import dataclass
from typing import Any

from thoth.train.estimate import Estimate


@dataclass(frozen=True)
class Challenger:
    """A candidate for a pool's challenger slots, as a showdown ranked it: the
    agent (a checkpoint by its path from the root, or a bot by name), the side
    it plays, and its score as an agent of its own population against that
    population's active pool, its mean with its variance."""

    agent: str
    side: str
    score: float
    variance: float

    @property
    def estimate(self) -> Estimate:
        return Estimate(self.score, self.variance)

    def record(self) -> dict[str, Any]:
        return {"agent": self.agent, "side": self.side, "score": self.score, "variance": self.variance}

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "Challenger":
        return cls(record["agent"], record["side"], record["score"], record["variance"])
