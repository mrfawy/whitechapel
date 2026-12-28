from dataclasses import dataclass


@dataclass(frozen=True)
class BestMember:
    """A population's best member as the benchmark's latest version names it
    (train/benchmark/active_mix.py): the one of the highest worst match, the
    hardest to beat of the members; its worst match, and the rival member it
    is against (None: it has no rival member)."""

    agent: str
    worstMatch: float
    hardest: str | None
