from dataclasses import dataclass, field


@dataclass(frozen=True)
class JudgedGame:
    """One traced game at the learner's positions (probes/critic.py): the run's
    critic's value at each, the discounted return that followed each, and,
    when a fresh critic is to learn from them, the learner's observation there."""

    values: list[float]
    returns: list[float]
    observations: list[dict] = field(default_factory=list)
