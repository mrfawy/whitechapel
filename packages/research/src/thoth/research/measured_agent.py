from dataclasses import dataclass
from datetime import datetime

from thoth.core.side import Side
from thoth.research.models import Job
from thoth.train.benchmark.benchmark_score import BenchmarkScore


@dataclass(frozen=True)
class MeasuredAgent:
    """An agent a study's done job produced, of its population `side`, with
    what the benchmark kept of it: its score on the latest pool it was
    measured on (whose anchors' mean compares across the whole study), and
    its score on the active pool, if it was measured on that one."""

    job: Job
    side: Side
    agent: str
    latest: BenchmarkScore | None
    current: BenchmarkScore | None

    @property
    def ended(self) -> datetime:
        """When its job ended."""
        return self.job.finished or self.job.added
