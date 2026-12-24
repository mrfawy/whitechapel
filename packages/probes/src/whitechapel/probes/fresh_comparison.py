from dataclasses import dataclass


@dataclass(frozen=True)
class FreshComparison:
    """A fresh critic against the run's (probes/fresh_critic.py), on the
    held-out half of a trace's learner positions: how many there were, and
    the share of their returns each critic explains (None: the returns don't vary)."""

    positions: int
    fresh: float | None
    run: float | None
