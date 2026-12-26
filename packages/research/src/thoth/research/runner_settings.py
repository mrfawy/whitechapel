from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class RunnerSettings:
    """A runner's settings, the runner command's options: the jobs it runs at a time."""

    parallel: int = option(default=1, helpText="jobs at a time, each in a process of its own")
