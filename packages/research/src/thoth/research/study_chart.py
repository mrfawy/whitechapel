from dataclasses import dataclass

from thoth.research.chart_point import ChartPoint


@dataclass(frozen=True)
class StudyChart:
    """What one population's progress plot shows, by job number: the
    benchmark's members and the agents tried besides, by rating; where each
    promotion came, after the last job that ended before it; the benchmark's
    best member, the hardest to beat, the agent to deploy; and the latest
    version's mix, each job's share of it (its weights summed by job number:
    the anchors' at 0)."""

    jobs: int  # the last job number
    members: tuple[ChartPoint, ...]
    tried: tuple[ChartPoint, ...]
    promotions: tuple[tuple[int, float], ...]  # each version after the anchors', and where its line is
    best: ChartPoint | None  # none: the mix not solved yet
    mixVersion: int
    mix: tuple[tuple[int, float], ...]  # a job number and its share; none: the mix not solved yet
