"""The warm-up (training/curriculum/, doc/rl-review.md R6.6): per side, a new
network copies the side's sensible bot."""

from pathlib import Path

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.checkpoint import Checkpoint
from rl.networks import NetworkSpec
from rl.side import Side
from training.curriculum import __main__ as cli
from training.curriculum.curriculum import Curriculum
from training.curriculum.progress import warmupProgress
from training.curriculum.stages import WARM_UP
from training.imitation.imitation_result import ImitationResult
from training.imitation.imitation_stage import ImitationStage

SMALL = NetworkSpec(hidden=8, layers=1)


class FakeImitator:
    """Stands in for imitate.run: saves a new network at `out` and reports `rate`."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[tuple[str, Side, NetworkSpec, int]] = []

    def __call__(self, stage: ImitationStage, side: Side, network: NetworkSpec, seed: int, out: Path):
        self.calls.append((stage.name, side, network, seed))
        Checkpoint.new(side, network, {"stage": stage.name}).save(out)
        return ImitationResult(self.rate, self.teacherRate, 0.75, stage.passShare)


def warmUp(tmp_path: Path, imitator: FakeImitator, side: Side = Side.jack) -> Curriculum:
    return Curriculum("warm", side, WARM_UP[side], SMALL, seed=4, imitator=imitator, root=tmp_path / "curricula")


def test_the_warm_up_leaves_the_copy_and_its_verdict_for_the_league(tmp_path):
    imitator = FakeImitator(rate=0.3, teacherRate=0.45)
    c = warmUp(tmp_path, imitator)
    result = c.run()
    assert result == tmp_path / "curricula" / "warm" / "jack.pt" == Curriculum.resultOf("warm", Side.jack, c.dir.parent)
    assert imitator.calls == [("imitate-evasive", Side.jack, SMALL, 4)]
    assert Checkpoint.load(result).meta["stage"] == "imitate-evasive"
    assert c.verdictPath().read_text() == (
        "imitate-evasive: not passed, 30% against heuristic, random (evasive 45%, pass at 80% of it), "
        "its moves 75% of the time\n"
    )


def test_a_side_whose_network_is_there_is_never_trained_again(tmp_path):
    imitator = FakeImitator()
    warmUp(tmp_path, imitator).run()
    warmUp(tmp_path, imitator).run()
    assert len(imitator.calls) == 1
    # a running league's warm-up, whatever made it, keeps its base networks
    earlier = tmp_path / "curricula" / "warm" / "police.pt"
    Checkpoint.new(Side.police, SMALL, {"run": "an earlier warm-up"}).save(earlier)
    warmUp(tmp_path, imitator, Side.police).run()
    assert len(imitator.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "an earlier warm-up"


def test_the_warm_up_progress_says_which_sides_are_done(tmp_path):
    warmUp(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  jack: done"] and lines[2].startswith("    imitate-evasive: PASSED")
    assert lines[3:] == ["  police: not yet"]


def test_the_command_line_makes_jacks_network_then_the_polices(monkeypatch):
    runs = []
    monkeypatch.setattr(cli, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main(["--name", "warm1", "--net", "gnn", "--layers", "2", "--hidden", "32"])
    assert [r[:3] for r in runs] == [("warm1", side, WARM_UP[side]) for side in Side]
    assert runs[0][3] == NetworkSpec(hidden=32, layers=2)
    runs.clear()
    cli.main(["--name", "p", "--side", "police"])
    assert [r[1] for r in runs] == [Side.police]


def test_each_side_copies_its_sensible_bot():
    assert WARM_UP[Side.jack].teacher == "evasive" and WARM_UP[Side.police].teacher == "heuristic"
    assert "heuristic" in WARM_UP[Side.jack].opponents and "evasive" in WARM_UP[Side.police].opponents
