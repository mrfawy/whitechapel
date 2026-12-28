from dataclasses import dataclass

from thoth.research.job_example import Changes


@dataclass(frozen=True)
class JobStep:
    """One job of a study as a step of its experiments: its label and number,
    what it does (its method), the job it started from (None: from scratch),
    and its ideas: the keys it changed from that job's config (from scratch:
    from its game's example config) to a value of its own, not the example's
    nor a default, but what it plays against."""

    label: str
    number: int
    method: str
    parent: str | None
    ideas: Changes
