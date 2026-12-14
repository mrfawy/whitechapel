"""TensorBoard in the background (train/tasks/tensorboard.py)."""

import pytest

from whitechapel.train.tasks.tensorboard import TensorBoard


class FakeProcesses:
    """Starts and kills nothing: records what TensorBoard asks for, and comes up
    after `upAfter` checks."""

    def __init__(self, upAfter: int):
        self.upAfter, self.checks = upAfter, 0
        self.started: list[list[str]] = []
        self.killed: list[int] = []

    def isUp(self, url: str) -> bool:
        self.checks += 1
        return bool(self.started) and self.checks > self.upAfter

    def start(self, command: list[str], log) -> int:
        self.started.append(command)
        return 4242

    def kill(self, pid: int) -> None:
        self.killed.append(pid)

    def sleep(self, seconds: float) -> None:
        return

    def board(self, tmp_path) -> TensorBoard:
        return TensorBoard(tmp_path, 6010, "0.0.0.0", self, patience=5)


def test_start_runs_one_tensorboard_and_waits_until_it_answers(tmp_path):
    processes = FakeProcesses(upAfter=3)
    assert processes.board(tmp_path).start() == "TensorBoard: http://localhost:6010"
    [command] = processes.started
    assert command[-6:] == ["--logdir", str(tmp_path / "tb"), "--port", "6010", "--host", "0.0.0.0"]
    assert (tmp_path / "tensorboard.pid").read_text() == "4242\n"
    assert processes.board(tmp_path).start() == "TensorBoard already running: http://localhost:6010"
    assert len(processes.started) == 1


def test_a_tensorboard_that_never_answers_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="tensorboard.log"):
        FakeProcesses(upAfter=100).board(tmp_path).start()


def test_stop_ends_the_tensorboard_start_began(tmp_path):
    processes = FakeProcesses(upAfter=0)
    board = processes.board(tmp_path)
    assert board.stop() == "TensorBoard isn't running (no tensorboard.pid)"
    board.start()
    assert board.stop() == "TensorBoard stopped"
    assert processes.killed == [4242] and not (tmp_path / "tensorboard.pid").exists()
