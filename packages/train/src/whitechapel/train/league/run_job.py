from dataclasses import dataclass
from pathlib import Path

from whitechapel.train.league.models import Role
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True)
class RunJob:
    """A league training run to do, in plain values, so a worker process can
    take it: the run's config, its opponents (the other side's players' specs,
    one drawn per game by weight), the start of its name, where its
    checkpoints go, and what it is for (its record in the registry, the
    generation, the learner's role)."""

    responseId: int
    config: TrainConfig
    opponentSpecs: tuple[str, ...]
    weights: tuple[float, ...]
    runPrefix: str
    checkpoints: Path
    generation: int
    role: Role
