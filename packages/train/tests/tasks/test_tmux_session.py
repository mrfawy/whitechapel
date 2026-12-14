"""A command in a detached tmux session (train/tasks/tmux_session.py)."""

import subprocess

from whitechapel.train.tasks.tmux_session import TmuxSession


class FakeTmux:
    """Answers the tmux and pkill commands a session runs, and records them. The
    session ends `endsAfter` checks after Ctrl-C (None: it never does)."""

    def __init__(self, *, running: bool, endsAfter: int | None = 0):
        self.isRunning, self.endsAfter = running, endsAfter
        self.commands: list[list[str]] = []
        self.checksSinceStop: int | None = None

    def run(self, command: list[str], **_) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if command[:2] == ["tmux", "has-session"]:
            if self.checksSinceStop is not None:
                self.checksSinceStop += 1
                if self.endsAfter is not None and self.checksSinceStop > self.endsAfter:
                    self.isRunning = False
            return subprocess.CompletedProcess(command, 0 if self.isRunning else 1, "")
        if command[:2] == ["tmux", "send-keys"]:
            self.checksSinceStop = 0
        if command[:2] == ["tmux", "list-panes"]:
            return subprocess.CompletedProcess(command, 0, "4242\n")
        if command[:2] == ["tmux", "new-session"]:
            self.isRunning = True
        return subprocess.CompletedProcess(command, 0, "")

    def ran(self, *start: str) -> list[list[str]]:
        return [c for c in self.commands if c[: len(start)] == list(start)]


def session(tmux: FakeTmux) -> TmuxSession:
    return TmuxSession("league", tmux.run, lambda _: None, patience=5)


def test_start_runs_the_command_in_a_new_detached_session_once():
    tmux = FakeTmux(running=False)
    assert "running in tmux session league" in session(tmux).start(["make", "league", "ARGS=--envs 2"])
    [new] = tmux.ran("tmux", "new-session")
    assert new[2:5] == ["-d", "-s", "league"] and new[-1].endswith("make league 'ARGS=--envs 2'")
    assert new[-1].startswith("PATH=")  # uv's folder reaches a tmux server started earlier
    assert session(tmux).start(["make", "league"]) == "league is running already: tmux session league"
    assert len(tmux.ran("tmux", "new-session")) == 1


def test_stop_sends_ctrl_c_waits_and_ends_what_is_left_of_the_job():
    tmux = FakeTmux(running=True, endsAfter=2)
    assert session(tmux).stop() == "league stopped"
    assert tmux.ran("tmux", "send-keys") == [["tmux", "send-keys", "-t", "league", "C-c"]]
    assert tmux.ran("pkill") == [["pkill", "-s", "4242"]]  # the pane's processes, by its session
    assert not tmux.isRunning


def test_a_stuck_session_is_killed_after_its_patience():
    tmux = FakeTmux(running=True, endsAfter=None)
    assert session(tmux).stop() == "league stopped"
    assert len(tmux.ran("tmux", "has-session")) == 1 + 5 and tmux.ran("tmux", "kill-session")


def test_stopping_a_session_that_isnt_running_says_so():
    tmux = FakeTmux(running=False)
    assert session(tmux).stop() == "league isn't running"
    assert not tmux.ran("tmux", "send-keys")
