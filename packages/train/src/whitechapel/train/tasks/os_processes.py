import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class OsProcesses:
    """The machine's processes (a ProcessControl)."""

    def isUp(self, url: str) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return True
        except (urllib.error.URLError, OSError):
            return False

    def start(self, command: list[str], log: Path) -> int:
        """Start `command` in its own session (so stopping a job that started it
        leaves it running), its output in `log`; returns its process id."""
        with log.open("a") as out:
            return subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True).pid

    def kill(self, pid: int) -> None:
        os.kill(pid, signal.SIGTERM)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
