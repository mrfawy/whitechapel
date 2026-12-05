"""A command in a detached tmux session, which survives logout: the league on
the training machine (make league-tmux, league-attach, league-stop).

    python -m whitechapel.train.tasks.tmux_session start <name> <command…>
    python -m whitechapel.train.tasks.tmux_session stop <name>
"""

import argparse
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from typing import Any


class TmuxSession:
    """The tmux session `name`, running one command."""

    def __init__(
        self,
        name: str,
        run: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        patience: int = 30,
    ):
        self.name, self.run, self.sleep = name, run, sleep
        self.patience = patience  # seconds a stopped command gets to end

    def running(self) -> bool:
        return self.run(["tmux", "has-session", "-t", self.name], capture_output=True).returncode == 0

    def start(self, command: list[str]) -> str:
        if self.running():
            return f"{self.name} is running already: tmux session {self.name}"
        # a tmux server started earlier has its own PATH, without uv's folder (ssh adds it)
        line = f"PATH={shlex.quote(os.environ.get('PATH', ''))} {shlex.join(command)}"
        self.run(["tmux", "new-session", "-d", "-s", self.name, "-c", os.getcwd(), line], check=True)
        return f"{self.name} running in tmux session {self.name} (detach: Ctrl-b d)"

    def stop(self) -> str:
        """Ctrl-C reaches the whole foreground job (make, uv, the league and its
        workers); killing the session alone would leave them running. Whatever
        outlives the session (it was its session leader) is ended too."""
        if not self.running():
            return f"{self.name} isn't running"
        panes = self.run(["tmux", "list-panes", "-t", self.name, "-F", "#{pane_pid}"], capture_output=True, text=True)
        self.run(["tmux", "send-keys", "-t", self.name, "C-c"], check=True)
        for _ in range(self.patience):
            if not self.running():
                break
            self.sleep(1)
        self.run(["tmux", "kill-session", "-t", self.name], capture_output=True)  # gone already, unless stuck
        for leader in panes.stdout.split():
            self.run(["pkill", "-s", leader], capture_output=True)
        return f"{self.name} stopped"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["start", "stop"])
    p.add_argument("name", help="the tmux session")
    p.add_argument("command", nargs=argparse.REMAINDER, help="start: the command it runs")
    args = p.parse_args(argv)
    session = TmuxSession(args.name)
    if args.action == "start":
        if not args.command:
            p.error("start: the command to run")
        print(session.start(args.command))
    else:
        print(session.stop())


if __name__ == "__main__":
    main()
