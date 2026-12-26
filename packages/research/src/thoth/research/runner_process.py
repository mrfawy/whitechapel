import os
import socket
from dataclasses import dataclass

MARK = ":"  # between a runner's host and its process id, as a job records it


@dataclass(frozen=True)
class RunnerProcess:
    """A runner's process, as a job it claimed records it (host:pid), so the
    next runner to start can tell whether it is gone: a process on this host
    can be looked for, one on another host can't."""

    host: str
    pid: int

    @classmethod
    def current(cls) -> "RunnerProcess":
        return cls(socket.gethostname(), os.getpid())

    @classmethod
    def parse(cls, text: str) -> "RunnerProcess":
        """The process a job records (host:pid)."""
        host, _, pid = text.rpartition(MARK)
        return cls(host, int(pid))

    @property
    def text(self) -> str:
        return f"{self.host}{MARK}{self.pid}"

    @property
    def onThisHost(self) -> bool:
        return self.host == socket.gethostname()

    @property
    def gone(self) -> bool:
        """Whether no process of its id runs on this host (one of another user's runs: not gone)."""
        try:
            os.kill(self.pid, 0)  # signal 0 sends nothing: it only asks whether the process is there
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False
