"""The warm-up (training/curriculum/, doc/rl-review.md R6.6): per side, a new
network copies the side's sensible bot."""

from pathlib import Path

import pytest

pytest.importorskip("tianshou")  # needs the train group

from agents.checkpoint import Checkpoint
from agents.networks import NetworkSpec
from core.side import Side as AnySide
from rl.side import Side
from rl.whitechapel_game import WhitechapelGame
from tests.rl.league.helpers import saveCheckpoint
from tests.rl.whitechapel import GAME, GAME_OPTION
from training.curriculum import __main__ as cli
from training.curriculum import warm_up
from training.curriculum.curriculum import Curriculum
from training.curriculum.progress import warmupProgress
from training.curriculum.stages import warmUpStage
from training.imitation.imitation_result import ImitationResult
from training.imitation.imitation_stage import ImitationStage

SMALL = NetworkSpec(hidden=8, layers=1)
WARM_UP = {side: warmUpStage(GAME, side) for side in GAME.sides}


class FakeImitator:
    """Stands in for imitate.run: saves a new network at `out` and reports `rate`."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[tuple[str, AnySide, NetworkSpec, int]] = []

    def __call__(self, game, stage: ImitationStage, side: AnySide, network: NetworkSpec, seed: int, out: Path):
        self.calls.append((stage.name, side, network, seed))
        Checkpoint.new(game, side, network, {"stage": stage.name}).save(out)
        return ImitationResult(self.rate, self.teacherRate, 0.75, stage.passShare)


def warmUp(tmp_path: Path, imitator: FakeImitator, side: Side = Side.jack) -> Curriculum:
    return Curriculum(GAME, "warm", side, WARM_UP[side], SMALL, seed=4, imitator=imitator, root=tmp_path / "curricula")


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
    Checkpoint.new(GAME, Side.police, SMALL, {"run": "an earlier warm-up"}).save(earlier)
    warmUp(tmp_path, imitator, Side.police).run()
    assert len(imitator.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "an earlier warm-up"


def test_the_warm_up_progress_says_which_sides_are_done(tmp_path):
    warmUp(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(GAME.sides, tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  jack: done"] and lines[2].startswith("    imitate-evasive: PASSED")
    assert lines[3:] == ["  police: not yet"]


def test_the_command_line_makes_jacks_network_then_the_polices(monkeypatch):
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main([*GAME_OPTION, "--name", "warm1", "--net", "gnn", "--layers", "2", "--hidden", "32"])
    assert all(isinstance(r[0], WhitechapelGame) for r in runs)  # the game --game names
    assert [r[1:4] for r in runs] == [("warm1", side, WARM_UP[side]) for side in Side]
    assert runs[0][4] == NetworkSpec(hidden=32, layers=2)
    runs.clear()
    cli.main([*GAME_OPTION, "--name", "p", "--side", "police"])
    assert [r[2] for r in runs] == [Side.police]


def test_the_command_line_hands_each_side_its_import_as_teacher(monkeypatch, tmp_path):
    jack = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "jack.pt", Side.jack))
    police = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "police.pt", Side.police))
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main([*GAME_OPTION, "--name", "w2", "--side", "police", "--imports", jack, police])
    [(_, _, side, stage, *_)] = runs
    assert side == Side.police and stage == WARM_UP[Side.police].withImports(
        Side.police, {Side.jack: [jack], Side.police: [police]}
    )


def test_a_sides_import_is_its_teacher_and_the_other_sides_imports_its_opponents():
    imports: dict[AnySide, list[str]] = {
        Side.jack: ["training/leagues/fast1/deploy/jack.pt"],
        Side.police: ["fast1/deploy/police.pt"],
    }
    police = WARM_UP[Side.police].withImports(Side.police, imports)
    assert (police.name, police.teacher) == ("imitate-import-fast1-police", "fast1/deploy/police.pt")
    assert police.opponents == (*WARM_UP[Side.police].opponents, "training/leagues/fast1/deploy/jack.pt")
    assert (police.decisions, police.keep) == (WARM_UP[Side.police].decisions, WARM_UP[Side.police].keep)


def test_without_an_import_of_its_side_the_bot_stays_the_teacher():
    jack = WARM_UP[Side.jack].withImports(Side.jack, {Side.jack: [], Side.police: ["p.pt"]})
    assert (jack.name, jack.teacher) == ("imitate-evasive", "evasive")
    assert jack.opponents == ("heuristic", "random", "p.pt")
    assert WARM_UP[Side.jack].withImports(Side.jack, {}) == WARM_UP[Side.jack]


def test_a_side_has_at_most_one_teacher():
    with pytest.raises(ValueError, match="one police import can be the teacher, not 2"):
        WARM_UP[Side.police].withImports(Side.police, {Side.police: ["a.pt", "b.pt"]})


def test_the_verdict_names_an_imported_teacher_by_its_league(tmp_path):
    stage = WARM_UP[Side.police].withImports(Side.police, {Side.police: ["training/leagues/fast1/deploy/police.pt"]})
    c = Curriculum(GAME, "w2", Side.police, stage, SMALL, imitator=FakeImitator(0.9, 0.95), root=tmp_path / "curricula")
    c.run()
    assert c.verdictPath().read_text() == (
        "imitate-import-fast1-police: PASSED, 90% against evasive, shortest_path, wander "
        "(import-fast1-police 95%, pass at 80% of it), its moves 75% of the time\n"
    )


def test_each_side_copies_the_teacher_its_game_names():
    for side in GAME.sides:
        warmUp = GAME.warmUp(side)
        stage = WARM_UP[side]
        assert (stage.name, stage.teacher) == (f"imitate-{warmUp.teacher}", warmUp.teacher)
        assert (stage.opponents, stage.decisions, stage.keep) == (warmUp.opponents, warmUp.decisions, warmUp.keep)
