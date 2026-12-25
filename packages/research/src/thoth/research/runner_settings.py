from dataclasses import dataclass

from thoth.core.option import option
from thoth.train.benchmark.ruler_settings import RulerSettings


@dataclass(frozen=True)
class RunnerSettings(RulerSettings):
    """A runner's settings, the runner command's options: the jobs it runs at
    a time, and how it measures their agents on the benchmark (RulerSettings)."""

    parallel: int = option(default=1, helpText="jobs at a time, each in a process of its own")
