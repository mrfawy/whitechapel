from dataclasses import dataclass

from thoth.core.option import option
from thoth.train.train_config import TrainConfig


@dataclass(frozen=True)
class RunnerSettings:
    """A runner's settings, the runner command's options: the jobs it runs at
    a time, and the processes a benchmark measurement plays its games in."""

    parallel: int = option(default=1, helpText="jobs at a time, each in a process of its own")
    workers: int = option(default=TrainConfig.envs, helpText="processes a benchmark measurement plays its games in")
