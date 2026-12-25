"""The study's log in words (`queue log`): every attempt, kept or discarded."""

from thoth.research.models import Attempt
from thoth.research.study import Study
from thoth.telemetry.text_table import aligned
from thoth.train.benchmark.benchmark_score import percent, points

HEADER = [
    "#",
    "population",
    "job",
    "from",
    "change",
    "commit",
    "pool",
    "score",
    "difference",
    "verdict",
    "decisions",
]


def logListing(study: Study, population: str | None = None) -> str:
    """Every attempt (of `population`, when given), in order: its population,
    its job, the recipe it started from, what it changed, its commit, the
    benchmark's pool it was measured on (its log record), its score with its
    noise and its difference from the kept best with its noise, kept or
    discarded, the decisions its job trained."""
    attempts = study.log.attempts(population)
    if not attempts:
        return "no attempts yet"
    return "\n".join(aligned([HEADER] + [_row(number, attempt) for number, attempt in enumerate(attempts, 1)]))


def _row(number: int, attempt: Attempt) -> list[str]:
    job = attempt.job
    difference = attempt.differenceEstimate
    return [
        str(number),
        attempt.population,
        job.label,
        job.parent or "-",
        job.change or "-",
        job.commitText,
        str(attempt.pool),
        percent(attempt.scoreEstimate),
        "first" if difference is None else points(difference),
        "kept" if attempt.kept else "discarded",
        "-" if job.decisions is None else f"{job.decisions:,}",
    ]
