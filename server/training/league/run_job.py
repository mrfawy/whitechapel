from dataclasses import dataclass

from training.league.models import Role
from training.train_config import TrainConfig


@dataclass(frozen=True)
class RunJob:
    """A league training run to do, in plain values, so a worker process can
    take it: the run's config, its opponents (the other side's players' specs,
    one drawn per game by weight), the start of its name, and what it is for
    (its record in the registry, the generation, the learner's role)."""

    responseId: int
    config: TrainConfig
    opponentSpecs: tuple[str, ...]
    weights: tuple[float, ...]
    runPrefix: str
    generation: int
    role: Role
