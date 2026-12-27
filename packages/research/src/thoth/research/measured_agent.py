from dataclasses import dataclass
from datetime import datetime

from thoth.core.side import Side
from thoth.research.models import Job
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.estimate import Estimate


@dataclass(frozen=True)
class MeasuredAgent:
    """An agent a study's done job produced, of its population `side`, with
    what the benchmark keeps of it: its rating (from every game of it in the
    table), its score against the latest version's mix if it was measured
    against that one, whether it is a member, and its version: the one it
    joined, a member, or the latest it was measured against (None: never)."""

    job: Job
    side: Side
    agent: str
    rating: Estimate | None
    current: BenchmarkScore | None
    member: bool
    version: int | None

    @property
    def ended(self) -> datetime:
        """When its job ended."""
        return self.job.finished or self.job.added

    def point(self) -> tuple[int, Estimate] | None:
        """Where it shows among the study's other agents: the version it was
        last measured against and its rating (a member, or one unrated: None)."""
        if self.member or self.version is None or self.rating is None:
            return None
        return self.version, self.rating
