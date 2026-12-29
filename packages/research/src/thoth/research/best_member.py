from dataclasses import dataclass

from thoth.train.estimate import Estimate


@dataclass(frozen=True)
class BestMember:
    """A population's best member as the benchmark's latest version names it
    (train/benchmark/active_mix.py): the one of the highest worst match, the
    hardest to beat of the members; its worst match, and the rival member it
    is against (None: it has no rival member); and its rating (None: it has
    no game in the benchmark's table)."""

    agent: str
    worstMatch: float
    hardest: str | None
    rating: Estimate | None
