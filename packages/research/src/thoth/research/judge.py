import logging
from dataclasses import dataclass

from thoth.core.side import Side
from thoth.research.job_types import JOB_TYPES
from thoth.research.keep_rule import isKept
from thoth.research.models import Attempt, Job
from thoth.research.study import Study
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import percent, points

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Judge:
    """The keep rule applied to a finished job: each agent it produced
    measured on the benchmark's active pool with `ruler` (each score cached
    beside its agent), compared with its population's kept best measured on
    the same pool (again, if a promotion changed it since), kept or discarded
    by the rule (keep_rule.py), and logged."""

    study: Study
    ruler: BenchmarkRuler

    def judged(self, job: Job) -> list[Attempt]:
        """The job's attempts, logged in order."""
        setup = self.study.setup
        return [self.attempt(job, side, agent) for side, agent in JOB_TYPES[job.kind].agents(setup, job)]

    def attempt(self, job: Job, side: Side, agent: str) -> Attempt:
        """One agent of the job judged and logged."""
        score = self.ruler.score(agent, side).estimate()
        best = self.study.log.keptBest(side.value)
        bestScore = None if best is None else self.ruler.score(best.agent, side).estimate()
        difference = None if bestScore is None else score.minus(bestScore)
        attempt = Attempt(
            jobId=job.id,
            population=side.value,
            agent=agent,
            pool=self.ruler.pool.logRecord,
            score=score.value,
            scoreVariance=score.variance,
            best=None if best is None else best.agent,
            difference=None if difference is None else difference.value,
            differenceVariance=None if difference is None else difference.variance,
            kept=isKept(score, bestScore),
        )
        verdict = "kept" if attempt.kept else "discarded"
        against = "its population's first" if difference is None else f"{points(difference)} on the kept best"
        log.info(f"{job.label}: {side.value} {agent} scores {percent(score)}, {against}: {verdict}")
        return self.study.log.add(attempt)
