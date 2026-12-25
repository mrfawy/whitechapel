from dataclasses import dataclass

from thoth.core.option import option
from thoth.train.train_config import TrainConfig


@dataclass(frozen=True)
class RulerSettings:
    """How agents are measured on a benchmark, an option of every command
    that measures: the processes the games are played in."""

    workers: int = option(default=TrainConfig.envs, helpText="processes a benchmark measurement plays its games in")
