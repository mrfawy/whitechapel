"""TensorBoard in the background, for `make tensorboard` and the training
targets, which start it first. Its port and host come from the environment
(the repo's .env): TB_PORT (6006 unless set) and TB_HOST (localhost unless set;
0.0.0.0 makes it reachable from the LAN).

    python -m whitechapel.train.tasks.tensorboard start    # does nothing if it is up already
    python -m whitechapel.train.tasks.tensorboard stop
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from whitechapel.train import paths

PORT = 6006
HOST = "localhost"


def answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1):
            return True
    except (urllib.error.URLError, OSError):
        return False


def spawn(command: list[str], log: Path) -> int:
    """Start `command` in its own session (so stopping a job that started it
    leaves it running), its output in `log`; returns its process id."""
    with log.open("a") as out:
        return subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True).pid


class TensorBoard:
    """TensorBoard on `port`, showing the training runs' folder (logs/tb). Its
    output goes to logs/tensorboard.log and its process id to
    logs/tensorboard.pid, so `stop` ends the one `start` began."""

    def __init__(
        self,
        logs: Path,
        port: int = PORT,
        host: str = HOST,
        isUp: Callable[[str], bool] = answers,
        start: Callable[[list[str], Path], int] = spawn,
        kill: Callable[[int], None] = lambda pid: os.kill(pid, signal.SIGTERM),
        sleep: Callable[[float], None] = time.sleep,
        patience: int = 60,
    ):
        self.logs, self.port, self.host = logs, port, host
        self.isUp, self.startProcess, self.kill, self.sleep = isUp, start, kill, sleep
        self.patience = patience  # seconds it gets to come up
        self.url = f"http://localhost:{port}"
        self.pidFile = logs / "tensorboard.pid"

    def start(self) -> str:
        if self.isUp(self.url):
            return f"TensorBoard already running: {self.url}"
        tb = self.logs / "tb"
        tb.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "tensorboard.main", "--logdir", str(tb), "--port", str(self.port)]
        pid = self.startProcess([*command, "--host", self.host], self.logs / "tensorboard.log")
        self.pidFile.write_text(f"{pid}\n")
        for _ in range(self.patience):
            if self.isUp(self.url):
                return f"TensorBoard: {self.url}"
            self.sleep(1)
        raise RuntimeError(f"TensorBoard did not start, see {self.logs / 'tensorboard.log'}")

    def stop(self) -> str:
        if not self.pidFile.exists():
            return "TensorBoard isn't running (no tensorboard.pid)"
        pid = int(self.pidFile.read_text())
        self.pidFile.unlink()
        try:
            self.kill(pid)
        except ProcessLookupError:
            return "TensorBoard had stopped already"
        return "TensorBoard stopped"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["start", "stop"])
    args = p.parse_args(argv)
    board = TensorBoard(paths.LOGS, int(os.environ.get("TB_PORT") or PORT), os.environ.get("TB_HOST") or HOST)
    try:
        print(board.start() if args.action == "start" else board.stop())
    except RuntimeError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
