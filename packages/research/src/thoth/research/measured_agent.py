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
    against that one, and the version it joined the benchmark's members
    (None: it is not one)."""

    job: Job
    side: Side
    agent: str
    rating: Estimate | None
    current: BenchmarkScore | None
    joined: int | None

    @property
    def member(self) -> bool:
        return self.joined is not None

    @property
    def ended(self) -> datetime:
        """When its job ended."""
        return self.job.finished or self.job.added
