from pathlib import Path
from typing import Protocol


class ProcessControl(Protocol):
    """What TensorBoard asks of the machine: whether a URL answers, a command
    started in the background, a process killed, a pause. OsProcesses does it;
    a test passes a fake."""

    def isUp(self, url: str) -> bool: ...

    def start(self, command: list[str], log: Path) -> int:
        """Start `command` in the background, its output in `log`; returns its process id."""
        ...

    def kill(self, pid: int) -> None: ...

    def sleep(self, seconds: float) -> None: ...
