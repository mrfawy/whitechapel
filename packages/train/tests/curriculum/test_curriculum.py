"""The warm-up (train/curriculum/, doc/rl-review.md R6.6): per side, a new
network copies the side's sensible bot."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.side import Side as AnySide
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_game import ToyGame
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.curriculum import __main__ as cli
from whitechapel.train.curriculum import warm_up
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.stages import warmUpStage
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage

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


def warmUp(tmp_path: Path, imitator: FakeImitator, side: ToySide = ToySide.runner) -> Curriculum:
    return Curriculum(GAME, "warm", side, WARM_UP[side], SMALL, seed=4, imitator=imitator, root=tmp_path / "curricula")


def test_the_warm_up_leaves_the_copy_and_its_verdict_for_the_league(tmp_path):
    imitator = FakeImitator(rate=0.3, teacherRate=0.45)
    c = warmUp(tmp_path, imitator)
    result = c.run()
    expected = tmp_path / "curricula" / "warm" / "runner.pt"
    assert result == expected == Curriculum.resultOf("warm", ToySide.runner, c.dir.parent)
    assert imitator.calls == [("imitate-greedy", ToySide.runner, SMALL, 4)]
    assert Checkpoint.load(result).meta["stage"] == "imitate-greedy"
    assert c.verdictPath().read_text() == (
        "imitate-greedy: not passed, 30% against greedy, random (greedy 45%, pass at 80% of it), "
        "its moves 75% of the time\n"
    )


def test_a_side_whose_network_is_there_is_never_trained_again(tmp_path):
    imitator = FakeImitator()
    warmUp(tmp_path, imitator).run()
    warmUp(tmp_path, imitator).run()
    assert len(imitator.calls) == 1
    # a running league's warm-up, whatever made it, keeps its base networks
    earlier = tmp_path / "curricula" / "warm" / "chaser.pt"
    Checkpoint.new(GAME, ToySide.chaser, SMALL, {"run": "an earlier warm-up"}).save(earlier)
    warmUp(tmp_path, imitator, ToySide.chaser).run()
    assert len(imitator.calls) == 1 and Checkpoint.load(earlier).meta["run"] == "an earlier warm-up"


def test_the_warm_up_progress_says_which_sides_are_done(tmp_path):
    warmUp(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(GAME.sides, tmp_path / "curricula")
    assert lines[:2] == ["warm-up warm:", "  runner: done"] and lines[2].startswith("    imitate-greedy: PASSED")
    assert lines[3:] == ["  chaser: not yet"]


def test_the_command_line_makes_the_runners_network_then_the_chasers(monkeypatch):
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main([*GAME_OPTION, "--name", "warm1", "--actor-net", "gnn", "--actor-layers", "2", "--actor-hidden", "32"])
    assert all(isinstance(r[0], ToyGame) for r in runs)  # the game --game names
    assert [r[1:4] for r in runs] == [("warm1", side, WARM_UP[side]) for side in ToySide]
    assert runs[0][4] == NetworkSpec(hidden=32, layers=2)
    runs.clear()
    cli.main([*GAME_OPTION, "--name", "p", "--side", "chaser"])
    assert [r[2] for r in runs] == [ToySide.chaser]


def test_the_command_line_hands_each_side_its_import_as_teacher(monkeypatch, tmp_path):
    runner = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "runner.pt", ToySide.runner))
    chaser = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "chaser.pt", ToySide.chaser))
    runs = []
    monkeypatch.setattr(warm_up, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append(a)})())
    cli.main([*GAME_OPTION, "--name", "w2", "--side", "chaser", "--imports", runner, chaser])
    [(_, _, side, stage, *_)] = runs
    assert side == ToySide.chaser and stage == WARM_UP[ToySide.chaser].withImports(
        ToySide.chaser, {ToySide.runner: [runner], ToySide.chaser: [chaser]}
    )


def test_a_sides_import_is_its_teacher_and_the_other_sides_imports_its_opponents():
    imports: dict[AnySide, list[str]] = {
        ToySide.runner: ["training/leagues/fast1/deploy/runner.pt"],
        ToySide.chaser: ["fast1/deploy/chaser.pt"],
    }
    chaser = WARM_UP[ToySide.chaser].withImports(ToySide.chaser, imports)
    assert (chaser.name, chaser.teacher) == ("imitate-import-fast1-chaser", "fast1/deploy/chaser.pt")
    assert chaser.opponents == (*WARM_UP[ToySide.chaser].opponents, "training/leagues/fast1/deploy/runner.pt")
    assert (chaser.decisions, chaser.keep) == (WARM_UP[ToySide.chaser].decisions, WARM_UP[ToySide.chaser].keep)


def test_without_an_import_of_its_side_the_bot_stays_the_teacher():
    runner = WARM_UP[ToySide.runner].withImports(ToySide.runner, {ToySide.runner: [], ToySide.chaser: ["c.pt"]})
    assert (runner.name, runner.teacher) == ("imitate-greedy", "greedy")
    assert runner.opponents == ("greedy", "random", "c.pt")
    assert WARM_UP[ToySide.runner].withImports(ToySide.runner, {}) == WARM_UP[ToySide.runner]


def test_a_side_has_at_most_one_teacher():
    with pytest.raises(ValueError, match="one chaser import can be the teacher, not 2"):
        WARM_UP[ToySide.chaser].withImports(ToySide.chaser, {ToySide.chaser: ["a.pt", "b.pt"]})


def test_the_verdict_names_an_imported_teacher_by_its_league(tmp_path):
    imports: dict[AnySide, list[str]] = {ToySide.chaser: ["training/leagues/fast1/deploy/chaser.pt"]}
    stage = WARM_UP[ToySide.chaser].withImports(ToySide.chaser, imports)
    imitator = FakeImitator(0.9, 0.95)
    c = Curriculum(GAME, "w2", ToySide.chaser, stage, SMALL, imitator=imitator, root=tmp_path / "curricula")
    c.run()
    assert c.verdictPath().read_text() == (
        "imitate-import-fast1-chaser: PASSED, 90% against greedy, random "
        "(import-fast1-chaser 95%, pass at 80% of it), its moves 75% of the time\n"
    )


def test_each_side_copies_the_teacher_its_game_names():
    for side in GAME.sides:
        warmUp = GAME.warmUp(side)
        stage = WARM_UP[side]
        assert (stage.name, stage.teacher) == (f"imitate-{warmUp.teacher}", warmUp.teacher)
        assert (stage.opponents, stage.decisions, stage.keep) == (warmUp.opponents, warmUp.decisions, warmUp.keep)
