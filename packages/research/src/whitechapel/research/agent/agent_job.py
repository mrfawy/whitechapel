from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path


@dataclass(frozen=True)
class AgentJob:
    """One call of an agent (any model with tool use): its instructions file,
    what it is given, the commands it may run (named in its prompt), where it
    works, and how long it may take."""

    instructions: Path
    inputs: dict[str, str]
    commands: tuple[str, ...]
    workdir: Path
    deadline: timedelta
