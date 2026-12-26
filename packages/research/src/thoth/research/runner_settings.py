from dataclasses import dataclass

from thoth.core.option import option


@dataclass(frozen=True)
class RunnerSettings:
    """A runner's settings, the runner command's options: the jobs it runs at
    a time, and how long it waits for a job once none runs or can start."""

    parallel: int = option(default=1, helpText="jobs at a time, each in a process of its own")
    wait: int = option(
        default=0, helpText="minutes it waits for a job to add once none runs or can start, before it ends (0: at once)"
    )
